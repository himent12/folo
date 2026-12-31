//! What a `.folo` file holds, from its header alone.

use std::collections::BTreeMap;

use folo_nn::io::FileMetadata;
use folo_nn::io::safetensors::MAX_HEADER;
use serde::Deserialize;

use crate::detector::err;

/// The part of the header that describes the model. The rest lists the tensors.
#[derive(Deserialize)]
struct Header {
    #[serde(rename = "__metadata__", default)]
    metadata: BTreeMap<String, String>,
}

/// Bytes of a `.folo` file of `file_len` bytes up to the end of its header, given at least its first eight.
pub(crate) fn header_len(start: &[u8], file_len: usize) -> Result<usize, String> {
    let len = start.first_chunk::<8>().map(|n| u64::from_le_bytes(*n));
    let len = len.ok_or_else(|| format!("not a .folo file: only {} bytes", start.len()))?;
    if len > MAX_HEADER || len > file_len as u64 - 8 {
        return Err(format!(
            "not a .folo file, or cut off: a header of {len} bytes in a file of {file_len} bytes"
        ));
    }
    Ok(8 + len as usize)
}

/// The task of the model in a `.folo` file: `detect`, `segment`, `pose`, `obb`, `classify`, `semseg`, `depth`, `world`,
/// `omni` or another name that `folo.task` gives. Reads and checks the header only, so `bytes` may end after it, and
/// says nothing about the weights. (JS: `inspectModelTask`.)
pub fn inspect_model_task(bytes: &[u8]) -> Result<String, String> {
    let header = &bytes[8..header_len(bytes, bytes.len())?];
    let header: Header = serde_json::from_slice(header).map_err(|e| format!("not a .folo file: {e}"))?;
    Ok(FileMetadata::from_map(&header.metadata).map_err(err)?.task().as_str().to_string())
}

/// The JS class that loads the models of `task`, or `None` for one that this crate does not run.
pub fn loader_of(task: &str) -> Option<&'static str> {
    Some(match task {
        "detect" => "FoloDetector",
        "segment" => "FoloSegmenter",
        "pose" => "FoloPoseEstimator",
        "obb" => "FoloObbDetector",
        "classify" => "FoloClassifier",
        "semseg" => "FoloSemSeg",
        "depth" => "FoloDepth",
        "world" => "FoloWorld",
        "omni" => "FoloOmni",
        _ => return None,
    })
}

/// Rejects a readable `.folo` file with a model of another task than `want`, and names the class that loads it. Leaves
/// unreadable files to the parser and its messages.
pub(crate) fn check_task(bytes: &[u8], want: &str) -> Result<(), String> {
    match inspect_model_task(bytes) {
        Ok(task) if task != want => {
            let hint = loader_of(&task).map_or(String::new(), |class| format!("; load it with {class}"));
            Err(format!("this .folo file holds a `{task}` model, not a `{want}` model{hint}"))
        }
        _ => Ok(()),
    }
}
