//! Error type for folo-nn.

/// Result alias used throughout folo-nn.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can go wrong in a layer, an optimizer, or a `.folo` file.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A tensor op failed.
    #[error(transparent)]
    Core(#[from] folo_core::Error),
    /// Reading or writing a file failed.
    #[error("{path}: {source}")]
    Io {
        /// The file involved.
        path: String,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },
    /// Invalid safetensors container (docs/FORMAT.md).
    #[error("invalid safetensors file: {0}")]
    Format(String),
    /// Missing, malformed, or unsupported FOLO metadata.
    #[error("invalid .folo metadata: {0}")]
    Metadata(String),
    /// File does not match the target model, optimizer, or schedule.
    #[error("cannot load weights: {0}")]
    Load(String),
    /// Misconfigured or misused layer, optimizer, or schedule.
    #[error("{0}")]
    Invalid(String),
}

impl Error {
    pub(crate) fn io(path: &std::path::Path, source: std::io::Error) -> Self {
        Self::Io { path: path.display().to_string(), source }
    }
}
