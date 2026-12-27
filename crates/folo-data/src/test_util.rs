//! Shared fixtures and bitwise comparisons for data unit tests.

use crate::{BBox, Image, Rng, VfmMeta};
use std::path::Path;

/// Seeded byte stream for exact scalar and SIMD comparisons.
pub(crate) fn noisy_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.below(256) as u8).collect()
}

/// RGB image with the same byte pattern as [`noisy_bytes`].
pub(crate) fn noisy_image(seed: u64, w: u32, h: u32) -> Image {
    Image { width: w, height: h, data: noisy_bytes(seed, w as usize * h as usize * 3) }
}

/// Compare every float by its bit pattern, including the sign of zero.
#[track_caller]
pub(crate) fn assert_f32_bits_eq(got: &[f32], want: &[f32], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{ctx}[{i}]");
    }
}

/// Check class IDs and coordinate bits in output order.
#[track_caller]
pub(crate) fn assert_boxes_bit_exact(got: &[BBox], want: &[BBox], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.class, w.class, "{ctx}");
        assert_eq!(
            [g.cx.to_bits(), g.cy.to_bits(), g.w.to_bits(), g.h.to_bits()],
            [w.cx.to_bits(), w.cy.to_bits(), w.w.to_bits(), w.h.to_bits()],
            "{ctx}"
        );
    }
}

/// Write a VFM feature bank with one scale and a signed byte grid per image.
pub(crate) fn write_vfm_bank(
    dir: &Path,
    grid_h: usize,
    grid_w: usize,
    channels: usize,
    records: &[(&str, f32, Vec<i8>)],
) {
    std::fs::create_dir_all(dir).unwrap();
    let record_bytes = 4 + grid_h * grid_w * channels;
    let meta = VfmMeta {
        version: 1,
        model: "vit_large_patch14_reg4_dinov2.lvd142m".into(),
        license: "Apache-2.0".into(),
        grid_h,
        grid_w,
        channels,
        dtype: "i8".into(),
        layout: "hwc".into(),
        count: records.len(),
        record_bytes,
        files: records.iter().map(|(f, _, _)| (*f).to_string()).collect(),
    };
    std::fs::write(dir.join("meta.json"), serde_json::to_string_pretty(&meta).unwrap()).unwrap();
    let mut bin = Vec::with_capacity(records.len() * record_bytes);
    for (_, scale, q) in records {
        assert_eq!(q.len(), grid_h * grid_w * channels);
        bin.extend_from_slice(&scale.to_le_bytes());
        bin.extend(q.iter().map(|&v| v as u8));
    }
    std::fs::write(dir.join("features.bin"), bin).unwrap();
}
