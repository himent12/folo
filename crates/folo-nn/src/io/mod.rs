//! `.folo` files (docs/FORMAT.md): safetensors container, metadata, namespaces, loading, checkpoints, export,
//! and atomic file replace/publish.

mod checkpoint;
mod checksum;
mod export;
mod file;
mod lut;
mod meta;
mod payload;
mod publish;
mod replace;
pub mod safetensors;
mod soup;
mod task;

pub use checkpoint::{
    BestState, CheckpointMeta, CheckpointParts, FileContents, Resumed, RngState, checkpoint_contents,
    checkpoint_contents_any, checkpoint_contents_any_with_adapters, checkpoint_contents_any_with_extras,
    checkpoint_contents_any_with_lora, checkpoint_contents_with_adapters, checkpoint_contents_with_extras,
    save_checkpoint, save_checkpoint_any,
};
pub use checksum::{DATA_CRC_KEY, EMA_CRC_KEY, check_checkpoint, write_checkpoint};
pub use export::{
    export_module, export_module_any, export_tensors, export_tensors_any, fuse_bn_tensors, save_weights,
    save_weights_any, write_export, write_export_any, write_weights, write_weights_any,
};
pub use file::{
    FoloFile, LoadOptions, LoadReport, ModelFile, Namespace, Purpose, SkipReason, Skipped, Source,
    is_class_output,
};
pub use lut::{
    Lut1Summary, is_depthwise_weight, lut1_bits, pack_lut1_block, pack_lut1_bytes, pack_lut1_file,
    pack_lut1_path,
};
pub use meta::{
    FOLO2_SPEC, FOLO2_SPEC_LEGACY, FORMAT_VERSION, FileKind, FloatDType, Metadata, Metrics, ModelConfig,
    VALID_CONVNEXT_BACKBONES, VALID_VIT_BACKBONES, scale_row, scale_row_v2, scale_row_v2_spec,
    scale_row_v2_spec_wide,
};
pub use publish::{TEMP_PREFIX, publish_free, publish_new, temp_path};
pub use replace::{RenameRetry, rename_over, rename_over_observed, rename_over_with};
pub use soup::{
    SoupOptions, SoupSummary, soup_files, soup_to_bytes, soup_to_bytes_allow_single, validate_soup_inputs,
};
pub use task::{CustomMetadata, FileMetadata, TaskKind};

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::{Error, Result};

pub(super) fn to_json<T: serde::Serialize + ?Sized>(v: &T) -> String {
    serde_json::to_string(v).expect("header/metadata value serialises")
}

pub(super) fn parse_json<T: serde::de::DeserializeOwned>(key: &str, s: &str) -> Result<T> {
    serde_json::from_str(s).map_err(|e| Error::Metadata(format!("{key}: {e}")))
}

pub(super) fn req_meta<'a>(map: &'a BTreeMap<String, String>, key: &str, prefix: &str) -> Result<&'a str> {
    map.get(key).map(String::as_str).ok_or_else(|| Error::Metadata(format!("{prefix}`{key}`")))
}

macro_rules! ensure_err {
    ($cond:expr, $variant:ident, $($arg:tt)+) => {
        if !$cond {
            return Err($crate::Error::$variant(format!($($arg)+)));
        }
    };
}
pub(super) use ensure_err;

/// Create a uniquely named file with `create_new(true)` using a process-wide monotonic counter.
pub(super) fn create_unique_temp(
    mut make: impl FnMut(u64) -> PathBuf,
) -> std::io::Result<(PathBuf, std::fs::File)> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let tmp = make(NEXT.fetch_add(1, Ordering::Relaxed));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => return Ok((tmp, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
}

#[cfg(test)]
pub(super) fn dir_names(dir: &folo_test_support::TestDir) -> Vec<String> {
    let mut n: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    n.sort();
    n
}
