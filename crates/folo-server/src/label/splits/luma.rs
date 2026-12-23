//! Authoritative `64x36` local mean-luminance signatures and split-aware deduplication.
//!
//! Classic non-video jobs compare exact SHA-256 and 64-bit `dHash`. In video mode (`temporal_blocks`
//! or `dedup_local_luma: true`), `dHash` collisions are verified against a `64x36` rounded BT.601
//! luminance grid: frames are treated as visually distinct as soon as `> 6` cells differ by `>= 10`
//! (early-aborting on the 7th differing cell). This preserves moving subjects on fixed cameras while
//! keeping exact copies and re-encoded repeats out of every split.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;

use crate::error::Result;
use crate::index::write_atomic;

use super::super::dataset;
use super::SplitCandidate;

/// Width of the local luminance verification grid.
pub const LUMA_GRID_W: usize = 64;
/// Height of the local luminance verification grid.
pub const LUMA_GRID_H: usize = 36;
/// Total cells (`64 * 36 = 2304`) in one local luminance signature.
pub const LUMA_GRID_LEN: usize = LUMA_GRID_W * LUMA_GRID_H;
/// Minimum per-cell luminance delta (`0..=255`) counted as a local visual difference.
pub const LUMA_CELL_DIFF_THRESH: u8 = 10;
/// Maximum differing cells still treated as a near-duplicate (7th differing cell aborts as distinct).
pub const LUMA_MAX_DIFF_CELLS: usize = 6;

/// Computes the `64x36` rounded BT.601 mean-luminance grid of an RGB image.
///
/// Cell edges are `floor(i * extent / n)` for `extent >= n`, falling back to nearest single-pixel
/// spans (`floor(i * extent / n)..floor(i * extent / n) + 1`) for tiny images (`< 64x36`).
pub fn luma_grid_64x36(image: &folo_data::Image) -> [u8; LUMA_GRID_LEN] {
    let mut grid = [0u8; LUMA_GRID_LEN];
    let (w, h) = (image.width as usize, image.height as usize);
    if w == 0 || h == 0 {
        return grid;
    }
    let x_spans: [(usize, usize); LUMA_GRID_W] = std::array::from_fn(|gx| {
        let x0 = gx * w / LUMA_GRID_W;
        let x1 = if w >= LUMA_GRID_W { (gx + 1) * w / LUMA_GRID_W } else { x0 + 1 };
        (x0, x1)
    });
    let stride = w * 3;
    for gy in 0..LUMA_GRID_H {
        let y0 = gy * h / LUMA_GRID_H;
        let y1 = if h >= LUMA_GRID_H { (gy + 1) * h / LUMA_GRID_H } else { y0 + 1 };
        let dy = (y1 - y0) as u64;
        let mut sums = [0u64; LUMA_GRID_W];
        for y in y0..y1 {
            let row = &image.data[y * stride..(y + 1) * stride];
            for gx in 0..LUMA_GRID_W {
                let (x0, x1) = x_spans[gx];
                let slice = &row[x0 * 3..x1 * 3];
                sums[gx] += slice
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|px| 77 * px[0] as u64 + 150 * px[1] as u64 + 29 * px[2] as u64)
                    .sum::<u64>();
            }
        }
        let row_out = gy * LUMA_GRID_W;
        for gx in 0..LUMA_GRID_W {
            let (x0, x1) = x_spans[gx];
            let area = (x1 - x0) as u64 * dy;
            grid[row_out + gx] = ((sums[gx] + 128 * area) / (256 * area)) as u8;
        }
    }
    grid
}

/// Returns `true` when two `64x36` luminance grids are near-duplicates (`<= 6` cells differ by `>= 10`).
/// Aborts early on the 7th differing cell.
#[inline]
pub fn luma_grids_near_duplicate(a: &[u8; LUMA_GRID_LEN], b: &[u8; LUMA_GRID_LEN]) -> bool {
    let mut diff_cells = 0usize;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        if va.abs_diff(vb) >= LUMA_CELL_DIFF_THRESH {
            diff_cells += 1;
            if diff_cells > LUMA_MAX_DIFF_CELLS {
                return false;
            }
        }
    }
    true
}

/// Reads a persisted raw `2304`-byte luminance grid sidecar if present and well-formed.
pub(crate) fn read_luma_sig(path: &Path) -> Option<Arc<[u8; LUMA_GRID_LEN]>> {
    let bytes = std::fs::read(path).ok()?;
    let arr: [u8; LUMA_GRID_LEN] = bytes.try_into().ok()?;
    Some(Arc::new(arr))
}

/// Persists a raw `2304`-byte luminance grid sidecar atomically.
pub(crate) fn write_luma_sig(path: &Path, sig: &[u8; LUMA_GRID_LEN]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    write_atomic(path, sig)
}

struct HydratedHash {
    dhash: Option<u64>,
    digest: String,
    luma_sig: Option<Arc<[u8; LUMA_GRID_LEN]>>,
}

/// Ensures every candidate has verified `sha256` (and when `need_perceptual`, `dhash` and optional
/// `luma_sig`) derived from the same verified read. When `strict` is true (dataset export), every
/// eligible file — including uploads with cached hashes — is verified on disk before deduplication
/// so missing, unreadable, resized or byte-modified sources fail immediately rather than being
/// deduplicated away.
pub(super) fn hydrate_verified_hashes(
    train: &mut [SplitCandidate],
    val: &mut [SplitCandidate],
    test: &mut [SplitCandidate],
    need_perceptual: bool,
    use_local_luma: bool,
    strict: bool,
    warnings: &mut Vec<String>,
) -> Result<()> {
    let mut failed_reasons: Vec<String> = Vec::new();
    for slice in [train, val, test] {
        // First load any cached sidecar `.luma` files without decoding images.
        if need_perceptual && use_local_luma {
            for c in slice.iter_mut() {
                if c.luma_sig.is_none()
                    && let Some(path) = &c.luma_sig_path
                {
                    c.luma_sig = read_luma_sig(path);
                }
            }
        }
        let reads: Vec<std::result::Result<Option<HydratedHash>, dataset::WriteError>> = slice
            .par_iter()
            .map(|c| {
                let need_read = c.item.sha256.is_none()
                    || (need_perceptual && (c.dhash.is_none() || (use_local_luma && c.luma_sig.is_none())));
                if !need_read {
                    if !strict {
                        return Ok(None);
                    }
                    // Fast path for strict export: verify cached bytes still match the recorded SHA-256
                    // without re-decoding; any read error or digest mismatch falls through to full
                    // verified decode so Missing/Unreadable/DimensionsChanged/ContentChanged report accurately.
                    if let Some(expected) = c.item.sha256.as_deref()
                        && let Ok(bytes) = std::fs::read(&c.item.source)
                        && dataset::sha256_bytes(&bytes) == expected
                    {
                        return Ok(None);
                    }
                    folo_data::par::serial(|| {
                        dataset::read_verified_image(
                            &c.item.source,
                            &c.item.file,
                            (c.item.width, c.item.height),
                            c.item.sha256.as_deref(),
                            false,
                        )
                    })?;
                    return Ok(None);
                }
                let (_bytes, digest, decoded) = folo_data::par::serial(|| {
                    dataset::read_verified_image(
                        &c.item.source,
                        &c.item.file,
                        (c.item.width, c.item.height),
                        c.item.sha256.as_deref(),
                        true,
                    )
                })?;
                let dhash = need_perceptual.then(|| folo_data::dhash_image(&decoded));
                let luma_sig =
                    (need_perceptual && use_local_luma).then(|| Arc::new(luma_grid_64x36(&decoded)));
                Ok(Some(HydratedHash { dhash, digest, luma_sig }))
            })
            .collect();

        for (c, res) in slice.iter_mut().zip(reads) {
            match res {
                Ok(Some(h)) => {
                    if let Some(dh) = h.dhash {
                        c.dhash = Some(dh);
                    }
                    c.item.sha256 = Some(h.digest);
                    if let Some(sig) = h.luma_sig {
                        c.luma_sig = Some(sig);
                    }
                }
                Ok(None) => {}
                Err(err) => {
                    if strict {
                        return Err(err.into_api_error(true, "reading", &c.item.source));
                    }
                    if failed_reasons.len() < 3 {
                        failed_reasons.push(err.to_string());
                    } else {
                        failed_reasons.push(String::new());
                    }
                }
            }
        }
    }
    if !failed_reasons.is_empty() {
        let first = failed_reasons.iter().find(|s| !s.is_empty()).map(String::as_str).unwrap_or("");
        warnings.push(format!(
            "{} image(s) failed verification during deduplication preview (e.g. {first}).",
            failed_reasons.len()
        ));
    }
    Ok(())
}

/// Removes intra-split and cross-split exact (SHA-256) and optional perceptual (`dHash` + `64x36`
/// local luminance) duplicates across `train`, `val`, and `test`. Exact SHA-256 matches are always
/// deduplicated (`O(1)` hash lookup) across all clips and splits; when `max_dist` is `Some`,
/// `dHash` collisions are also checked (and optionally verified against `64x36` local luminance grids).
pub(super) fn deduplicate_splits(
    train: &mut Vec<SplitCandidate>,
    val: &mut Vec<SplitCandidate>,
    test: &mut Vec<SplitCandidate>,
    max_dist: Option<u32>,
    use_local_luma: bool,
) -> u64 {
    let mut dropped = 0u64;
    let mut seen_sha: HashSet<String> = HashSet::with_capacity(train.len() + val.len() + test.len());
    let mut kept_sigs: Vec<(u64, Option<Arc<[u8; LUMA_GRID_LEN]>>)> = if max_dist.is_some() {
        Vec::with_capacity(train.len() + val.len() + test.len())
    } else {
        Vec::new()
    };

    let mut filter_split = |split: &mut Vec<SplitCandidate>| {
        let mut kept = Vec::with_capacity(split.len());
        for cand in split.drain(..) {
            let exact_dup = cand.item.sha256.as_deref().is_some_and(|sha| seen_sha.contains(sha));
            let perceptual_dup = !exact_dup
                && max_dist.is_some_and(|max_d| {
                    cand.dhash.is_some_and(|dh| {
                        kept_sigs.iter().any(|(kh, kluma)| {
                            if folo_data::hamming_distance(dh, *kh) > max_d {
                                return false;
                            }
                            if use_local_luma
                                && let (Some(a), Some(b)) = (cand.luma_sig.as_deref(), kluma.as_deref())
                            {
                                return luma_grids_near_duplicate(a, b);
                            }
                            true
                        })
                    })
                });
            if exact_dup || perceptual_dup {
                dropped += 1;
            } else {
                if let Some(sha) = &cand.item.sha256 {
                    seen_sha.insert(sha.clone());
                }
                if max_dist.is_some()
                    && let Some(dh) = cand.dhash
                {
                    kept_sigs.push((dh, cand.luma_sig.clone()));
                }
                kept.push(cand);
            }
        }
        *split = kept;
    };

    // Protect the untouched `test` comparison set first (matching browser selectReviewFrames),
    // then `train`, then `val` (preserving established 2-split `train` -> `val` behavior when `test` is empty).
    filter_split(test);
    filter_split(train);
    filter_split(val);
    dropped
}

pub(super) fn compute_min_cross_split_dhash(
    train: &[SplitCandidate],
    val: &[SplitCandidate],
    test: &[SplitCandidate],
) -> Option<u32> {
    let mut min_d: Option<u32> = None;
    for (left, right) in [(train, val), (train, test), (val, test)] {
        for a in left {
            let Some(ah) = a.dhash else { continue };
            for b in right {
                if let Some(bh) = b.dhash {
                    let d = folo_data::hamming_distance(ah, bh);
                    min_d = Some(min_d.map_or(d, |m| m.min(d)));
                }
            }
        }
    }
    min_d
}
