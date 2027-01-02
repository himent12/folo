//! Error type for the data pipeline.

use crate::dataset::file_log;
use std::path::PathBuf;

/// Result alias used throughout folo-data.
pub type Result<T, E = DataError> = std::result::Result<T, E>;

/// Everything that can go wrong while opening, reading or generating data.
#[derive(Debug, thiserror::Error)]
pub enum DataError {
    /// A filesystem operation failed.
    #[error("io error at {}: {source}", crate::paths::shown(path))]
    Io {
        /// The file or directory involved.
        path: PathBuf,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },
    /// An image could not be decoded or encoded (`image error: …` for in-memory data, which has no path).
    #[error("{}", image_message(path, message))]
    Image {
        /// The image file (empty for in-memory data).
        path: PathBuf,
        /// What the codec reported.
        message: String,
    },
    /// A label file is malformed.
    #[error("bad label {}:{line}: {message}", crate::paths::shown(path))]
    Label {
        /// The label file.
        path: PathBuf,
        /// 1-based line number (0 when the whole file is affected).
        line: usize,
        /// What is wrong with it.
        message: String,
    },
    /// A dataset description (data.yaml, COCO JSON, directory layout) is invalid or not recognised.
    #[error("dataset format error: {0}")]
    Format(String),
    /// A dataset folder whose writer has not finished it ([`crate::unfinished`]).
    #[error(
        "{} is an unfinished dataset: `folo dataset synth` or `convert` is writing it or was stopped while writing \
         it (it has a {} file)",
        crate::paths::shown(.0),
        crate::unfinished::MARKER
    )]
    Unfinished(PathBuf),
    /// A file of a dataset opened with [`crate::open_recorded`] is not the one that was read then.
    #[error(
        "{} is not the file that was recorded when the dataset was opened: {message}",
        crate::paths::shown(path)
    )]
    Changed {
        /// The file.
        path: PathBuf,
        /// What is different.
        message: String,
    },
    /// An invalid configuration value.
    #[error("invalid config: {0}")]
    Config(String),
    /// An index past the end of a dataset.
    #[error("index {index} out of range for dataset of length {len}")]
    OutOfRange {
        /// The requested index.
        index: usize,
        /// The dataset length.
        len: usize,
    },
}

fn image_message(path: &std::path::Path, message: &str) -> String {
    if path.as_os_str().is_empty() {
        format!("image error: {message}")
    } else {
        format!("image error at {}: {message}", crate::paths::shown(path))
    }
}

impl DataError {
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        DataError::Io { path: path.into(), source }
    }

    pub(crate) fn image(path: impl Into<PathBuf>, message: impl ToString) -> Self {
        DataError::Image { path: path.into(), message: message.to_string() }
    }
}

/// Guards `path` and reads its contents as raw bytes.
pub(crate) fn read_guarded(path: &std::path::Path) -> Result<Vec<u8>> {
    let bytes = crate::guard::check(path)
        .and_then(|()| crate::read::read_whole(path))
        .map_err(|e| DataError::io(path, e))?;
    file_log::note(path, file_log::FileRole::Description, &bytes)?;
    Ok(bytes)
}

/// Guards `path` and reads its contents as UTF-8 text.
pub(crate) fn read_string_guarded(path: &std::path::Path) -> Result<String> {
    let text = crate::guard::check(path)
        .and_then(|()| std::fs::read_to_string(path))
        .map_err(|e| DataError::io(path, e))?;
    file_log::note(path, file_log::FileRole::Description, text.as_bytes())?;
    Ok(text)
}

/// Canonicalizes `path`, mapping errors to [`DataError::Io`].
pub(crate) fn canonicalize_io(path: &std::path::Path) -> Result<PathBuf> {
    std::fs::canonicalize(path).map_err(|e| DataError::io(path, e))
}

/// Writes `bytes` to `path`, mapping errors to [`DataError::Io`].
pub(crate) fn write_io(path: &std::path::Path, bytes: impl AsRef<[u8]>) -> Result<()> {
    std::fs::write(path, bytes).map_err(|e| DataError::io(path, e))
}

/// Retries a filesystem removal briefly on transient Windows sharing / directory-busy violations.
pub(crate) fn retry_windows_rm(
    tries: usize,
    sleep_ms: u64,
    mut op: impl FnMut() -> std::io::Result<()>,
) -> std::io::Result<()> {
    let mut attempt = 0;
    loop {
        match op() {
            Err(e)
                if attempt < tries
                    && (e.kind() == std::io::ErrorKind::PermissionDenied
                        || (cfg!(windows) && matches!(e.raw_os_error(), Some(32 | 145)))) =>
            {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_millis(sleep_ms));
            }
            done => return done,
        }
    }
}

/// Returns `Err(DataError::Config(format!(...)))`.
macro_rules! bail_cfg {
    ($($arg:tt)*) => {
        return Err($crate::error::DataError::Config(format!($($arg)*)))
    };
}
pub(crate) use bail_cfg;

/// Returns `Err(DataError::Format(format!(...)))`.
macro_rules! bail_fmt {
    ($($arg:tt)*) => {
        return Err($crate::error::DataError::Format(format!($($arg)*)))
    };
}
pub(crate) use bail_fmt;

/// Returns `Err(DataError::Config(format!(...)))` unless `$cond` holds.
macro_rules! ensure_cfg {
    ($cond:expr, $($arg:tt)*) => {{
        let ok: bool = $cond;
        if !ok {
            $crate::error::bail_cfg!($($arg)*);
        }
    }};
}
pub(crate) use ensure_cfg;

/// Returns `Err(DataError::Format(format!(...)))` unless `$cond` holds.
macro_rules! ensure_fmt {
    ($cond:expr, $($arg:tt)*) => {{
        let ok: bool = $cond;
        if !ok {
            $crate::error::bail_fmt!($($arg)*);
        }
    }};
}
pub(crate) use ensure_fmt;
