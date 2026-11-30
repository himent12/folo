//! `.folo` files (docs/FORMAT.md): the safetensors container, metadata, namespaces, strict and partial
//! loading, checkpoints and export.
//!
//! - [`safetensors`]: the container, read with docs/FORMAT.md's acceptance rules and written in FOLO's layout.
//! - `meta.rs`: `__metadata__` ([`Metadata`]), [`ModelConfig`] (`folo` v1 and `folo2` v2-Iso), and the scale
//!   tables ([`scale_row`], [`scale_row_v2`]).
//! - `file.rs`: [`ModelFile`], an opened file, its namespaces and the strict / partial loading rules
//!   ([`LoadOptions`], [`LoadReport`]).
//! - `checkpoint.rs`: the full training state ([`save_checkpoint`], [`checkpoint_contents`]).
//! - `export.rs`: weights files and export ([`save_weights`], [`write_export`]): Conv+BN fusion, optional `F16`.
//! - `replace.rs`: [`rename_over`], the temporary-file-then-rename step of every atomic write, retried while
//!   another program holds the target open on Windows.
//! - `publish.rs`: [`publish_new`] / [`publish_free`], giving a finished temporary file ([`temp_path`]) a name only
//!   while no file has it, in one step: exports and uploaded models, which never replace a file.

mod checkpoint;
mod export;
mod file;
mod meta;
mod publish;
mod replace;
pub mod safetensors;

pub use checkpoint::{
    BestState, CheckpointMeta, CheckpointParts, FileContents, Resumed, RngState, checkpoint_contents,
    save_checkpoint,
};
pub use export::{export_module, export_tensors, fuse_bn_tensors, save_weights, write_export, write_weights};
pub use file::{
    LoadOptions, LoadReport, ModelFile, Namespace, Purpose, SkipReason, Skipped, Source, is_class_output,
};
pub use meta::{
    FOLO2_SPEC, FOLO2_SPEC_LEGACY, FORMAT_VERSION, FileKind, FloatDType, Metadata, Metrics, ModelConfig,
    scale_row, scale_row_v2, scale_row_v2_spec,
};
pub use publish::{TEMP_PREFIX, publish_free, publish_new, temp_path};
pub use replace::{RenameRetry, rename_over, rename_over_observed, rename_over_with};
