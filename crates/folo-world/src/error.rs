//! Error types for `folo-world`.

use thiserror::Error;

/// Error returned by world-model construction, sampling, rollout, IO, training, or evaluation.
#[derive(Debug, Error)]
pub enum WorldError {
    /// Error from `folo-core` tensor or autograd operations.
    #[error("core error: {0}")]
    Core(#[from] folo_core::Error),

    /// Error from `folo-nn` layers, optimizers, EMA, or `.folo` IO.
    #[error("nn error: {0}")]
    Nn(#[from] folo_nn::Error),

    /// Error from `folo-data` episode datasets, environments, or sequence loaders.
    #[error("data error: {0}")]
    Data(#[from] folo_data::DataError),

    /// Invalid configuration, tensor shape, action, or runtime state.
    #[error("invalid world argument: {0}")]
    Invalid(String),

    /// Filesystem or stream IO error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// Training or evaluation was cancelled cleanly via a stop flag.
    #[error("world run stopped")]
    Stopped,
}

/// Convenience result alias for `folo-world`.
pub type Result<T> = std::result::Result<T, WorldError>;
