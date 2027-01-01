//! Canonical 80-class MS COCO detection label table and COCO-fitted checkpoint identity checks.

use std::fmt::Write as _;

use folo_nn::io::{Metadata, ModelFile};
use sha2::{Digest, Sha256};

/// Optional `.folo` metadata key explicitly declaring whether COCO-fitted post-processing
/// (`dfl-rank` and RGB `refine_edges`) applies (`"true"` or `"false"`).
pub const COCO_FIT_META_KEY: &str = "folo.coco_fit";

/// Official SHA-256 digests of published COCO checkpoints (`docs/BENCHMARKS.md`) whose immutable
/// release binaries predate [`COCO_FIT_META_KEY`].
pub const PUBLISHED_COCO_SHA256: &[&str] = &[
    // `models-v2` release: `folo-n.folo` (Nano compact box head, COCO)
    "c594c3b36737bb3c4a8048781b09b54b2309195223141f4ba44425b645d58565",
    // `models-v2` release: `folo-s.folo` (Small v2-Plus, COCO)
    "74ebda5b0e8dfb60101b38470d58e4ee7e397199c31c226f264e94fc6d8caff2",
    // Previous `models` release: `folo-n.folo` (COCO)
    "73b7c21f36fa60ce7c5c2ca5b4f499dcd2e4d398db707c22a8a957bb7ba0d385",
    // Previous `models` release: `folo-s.folo` (COCO)
    "d54060c466e0f9c6ed534ec66b25c3f80d08e35bfb96f2a32c965043292214c4",
];

/// Standard 80 MS COCO detection class names in canonical 0-based index order.
pub const COCO_CLASSES: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

/// True when `classes` matches the exact 80 canonical MS COCO detection labels in index order
/// (trimmed, ASCII case-insensitive).
pub fn is_coco_classes(classes: &[String]) -> bool {
    classes.len() == COCO_CLASSES.len()
        && classes.iter().zip(COCO_CLASSES).all(|(got, want)| got.trim().eq_ignore_ascii_case(want))
}

/// True when `sha256_hex` matches one of FOLO's [`PUBLISHED_COCO_SHA256`] checkpoints.
pub fn is_published_coco_sha256(sha256_hex: &str) -> bool {
    let trimmed = sha256_hex.trim();
    PUBLISHED_COCO_SHA256.iter().any(|&known| trimmed.eq_ignore_ascii_case(known))
}

/// Parse explicit [`COCO_FIT_META_KEY`] compatibility metadata from a `.folo` header (`Some(true)` for
/// `"true"`, `Some(false)` for `"false"`, `None` when absent or unrecognized).
pub fn metadata_coco_fit(meta: &Metadata) -> Option<bool> {
    match meta.extra.get(COCO_FIT_META_KEY).map(|s| s.trim()) {
        Some("true") => Some(true),
        Some("false") => Some(false),
        _ => None,
    }
}

/// True when `file` is eligible for COCO-fitted post-processing via explicit [`COCO_FIT_META_KEY`]
/// metadata (`"true"`) or by matching a known [`PUBLISHED_COCO_SHA256`] release binary.
///
/// Only computes SHA-256 when [`COCO_FIT_META_KEY`] is absent and `file.metadata().classes` matches
/// the 80 canonical COCO labels, keeping custom/non-COCO loads zero-overhead.
pub fn file_has_coco_fit(file: &ModelFile) -> bool {
    let meta = file.metadata();
    match metadata_coco_fit(meta) {
        Some(explicit) => explicit,
        None => is_coco_classes(&meta.classes) && is_published_coco_sha256(&sha256_hex(file.raw_bytes())),
    }
}

/// Propagate verified COCO-fit eligibility from `file` onto derived `meta` (such as F16 or fused `.folo`
/// exports whose bytes have a new SHA-256 digest).
///
/// Only stamps `folo.coco_fit = "true"` when [`file_has_coco_fit`] is true; custom or unmarked files
/// (even with matching 80 COCO class names) are left unmarked.
pub fn propagate_coco_fit(file: &ModelFile, meta: &mut Metadata) {
    if file_has_coco_fit(file) {
        meta.extra.insert(COCO_FIT_META_KEY.into(), "true".into());
    } else if metadata_coco_fit(meta) == Some(true) {
        meta.extra.remove(COCO_FIT_META_KEY);
    }
}

/// Lowercase hex SHA-256 digest of `bytes` using the workspace `sha2` crate.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_hex_and_published_digests_are_well_formed() {
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        for &digest in PUBLISHED_COCO_SHA256 {
            assert_eq!(digest.len(), 64);
            assert!(is_published_coco_sha256(&digest.to_ascii_uppercase()));
        }
        // The registry names the same files. One that declares `COCO_FIT_META_KEY` itself would not need to be here.
        for p in folo_api::weights::PUBLISHED {
            assert!(is_published_coco_sha256(p.sha256), "{}", p.name);
        }
    }
}
