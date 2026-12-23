//! Canonical 80-class MS COCO detection label table and COCO-fitted checkpoint identity checks.

use folo_nn::io::{Metadata, ModelFile};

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
    } else if meta.extra.get(COCO_FIT_META_KEY).map(String::as_str) == Some("true") {
        meta.extra.remove(COCO_FIT_META_KEY);
    }
}

/// Lowercase hex FIPS 180-4 SHA-256 digest of `bytes` (zero extra dependencies, `wasm32`-clean).
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let compress = |state: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[i * 4], block[i * 4 + 1], block[i * 4 + 2], block[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, add) in state.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    };

    let (chunks, rem) = bytes.as_chunks::<64>();
    for block in chunks {
        compress(&mut h, block);
    }
    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    if rem.len() >= 56 {
        compress(&mut h, &tail);
        tail = [0u8; 64];
    }
    let bit_len = (bytes.len() as u64).wrapping_mul(8);
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &tail);

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(out, "{word:08x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn sha256_hex_matches_sha2_across_block_boundaries() {
        for len in [0usize, 1, 3, 55, 56, 57, 63, 64, 65, 119, 120, 128, 1024] {
            let data: Vec<u8> = (0..len).map(|i| ((i * 31 + 17) & 0xff) as u8).collect();
            let want: String = Sha256::digest(&data).iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(sha256_hex(&data), want, "len={len}");
        }
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        for &digest in PUBLISHED_COCO_SHA256 {
            assert_eq!(digest.len(), 64);
            assert!(is_published_coco_sha256(&digest.to_ascii_uppercase()));
        }
    }
}
