//! Weight-only LUT1 fitting: alternating 1-D k-means over standardized weights and least-squares group scales.
//!
//! The packed bytes are part of the `.folo` format's tests, so every sum here keeps the element order of the plain
//! loops it stands for. Only the search for the nearest codebook entry, which has one right answer, is vectorized.

use folo_core::f16;

/// Smallest group scale.
const MIN_SCALE: f32 = 1e-7;
/// Share of the weights that low bit widths keep as exact `F16` literals.
const SPILL_FRAC: f64 = 0.008;
/// Rounds of codebook and scale updates.
const ITERS: usize = 10;
/// Weights standardized, coded and summed at a time (whole groups), so all three passes find them in the L1 cache.
const BLOCK: usize = 4096;

/// A fitted block: `weight ≈ book[code] * scales[group]`, or a literal where `code == book.len()`.
pub(super) struct Fit {
    /// Sorted codebook, representable in `F16`.
    pub book: Vec<f32>,
    /// One scale per group, representable in `F16`.
    pub scales: Vec<f32>,
    /// One code per weight.
    pub codes: Vec<u8>,
}

/// Decision thresholds of a sorted codebook as a search tree in heap order: the root is `nodes[1]`, the children of
/// node `i` are `2i` and `2i + 1`.
///
/// Entry `k + 1` is nearer to `z` than entry `k` when `2z > book[k] + book[k + 1]`. In a sorted book that holds for a
/// prefix of the `k`, whose length is the code. The tree makes the comparisons of a binary search that halves
/// `0..book.len()`, so weights so extreme that the book has NaNs, and no such prefix, get that search's code too.
pub(super) struct Tree {
    nodes: [f32; 256],
    depth: u32,
}

impl Tree {
    pub(super) fn new(book: &[f32]) -> Self {
        let depth = book.len().next_power_of_two().trailing_zeros();
        debug_assert!((1..=8).contains(&depth));
        // Nothing is above the padding, so codes past the last entry are never reached.
        let mut nodes = [f32::INFINITY; 256];
        for level in 0..depth {
            for j in 0..1usize << level {
                let k = ((2 * j + 1) << (depth - level - 1)) - 1;
                if k + 1 < book.len() {
                    nodes[(1 << level) + j] = book[k] + book[k + 1];
                }
            }
        }
        Tree { nodes, depth }
    }

    /// Standardize `weights` into `z` and replace each code by that of the nearest entry, but keep those equal to
    /// `keep`.
    pub(super) fn assign(
        &self,
        weights: &[f32],
        scale: f32,
        keep: Option<u8>,
        codes: &mut [u8],
        z: &mut [f32],
    ) {
        let n = weights.len();
        assert!(codes.len() == n && z.len() == n);
        #[cfg(target_arch = "x86_64")]
        let done = if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the three slices have one length.
            unsafe {
                match self.depth {
                    3 => self.assign_avx2::<3>(weights, scale, keep, codes, z),
                    4 => self.assign_avx2::<4>(weights, scale, keep, codes, z),
                    5 => self.assign_avx2::<5>(weights, scale, keep, codes, z),
                    6 => self.assign_avx2::<6>(weights, scale, keep, codes, z),
                    7 => self.assign_avx2::<7>(weights, scale, keep, codes, z),
                    8 => self.assign_avx2::<8>(weights, scale, keep, codes, z),
                    _ => 0,
                }
            }
        } else {
            0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let done = 0;
        self.assign_scalar(&weights[done..], scale, keep, &mut codes[done..], &mut z[done..]);
    }

    pub(super) fn assign_scalar(
        &self,
        weights: &[f32],
        scale: f32,
        keep: Option<u8>,
        codes: &mut [u8],
        z: &mut [f32],
    ) {
        for ((&v, code), z) in weights.iter().zip(codes).zip(z) {
            *z = v / scale;
            if Some(*code) != keep {
                let (x, mut node) = (2.0 * *z, 1usize);
                for _ in 0..self.depth {
                    node = 2 * node + usize::from(x > self.nodes[node & 255]);
                }
                *code = (node - (1 << self.depth)) as u8;
            }
        }
    }

    /// [`Tree::assign_scalar`] for the leading multiple of eight elements, whose count it returns.
    ///
    /// # Safety
    /// The CPU has AVX2, and `weights`, `codes` and `z` have one length.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn assign_avx2<const DEPTH: usize>(
        &self,
        weights: &[f32],
        scale: f32,
        keep: Option<u8>,
        codes: &mut [u8],
        z: &mut [f32],
    ) -> usize {
        use std::arch::x86_64::*;
        const { assert!(DEPTH <= 8) };
        let nodes = self.nodes.as_ptr();
        // SAFETY: the largest offset read here is 24 + 8 = 32 of 256 nodes.
        let (l0, l1, l2, l3, l4, l4_high) = unsafe {
            (
                _mm256_set1_ps(*nodes.add(1)),
                _mm256_loadu_ps(nodes.add(2)),
                _mm256_loadu_ps(nodes.add(4)),
                _mm256_loadu_ps(nodes.add(8)),
                _mm256_loadu_ps(nodes.add(16)),
                _mm256_loadu_ps(nodes.add(24)),
            )
        };
        let (scale, keep_code) = (_mm256_set1_ps(scale), _mm_set1_epi8(keep.unwrap_or(0) as i8));
        let low_bytes = _mm256_setr_epi8(
            0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12, -1, -1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1,
        );
        let end = weights.len() & !7;
        let mut i = 0;
        while i < end {
            // SAFETY: `i + 8 <= end`, within all three slices.
            let standard = unsafe {
                let s = _mm256_div_ps(_mm256_loadu_ps(weights.as_ptr().add(i)), scale);
                _mm256_storeu_ps(z.as_mut_ptr().add(i), s);
                s
            };
            // Doubling is exact, or overflows as `2.0 * z` does.
            let x = _mm256_add_ps(standard, standard);
            // `j` is the position within a level: below `2^level` in every lane.
            let mut j = _mm256_setzero_si256();
            for level in 0..DEPTH {
                let node = match level {
                    0 => l0,
                    1 => _mm256_permutevar8x32_ps(l1, j),
                    2 => _mm256_permutevar8x32_ps(l2, j),
                    3 => _mm256_permutevar8x32_ps(l3, j),
                    4 => {
                        let (low, high) =
                            (_mm256_permutevar8x32_ps(l4, j), _mm256_permutevar8x32_ps(l4_high, j));
                        _mm256_blendv_ps(low, high, _mm256_castsi256_ps(_mm256_slli_epi32::<28>(j)))
                    }
                    // SAFETY: `2^level + j < 2^(level + 1) <= 256`.
                    _ => unsafe { _mm256_i32gather_ps::<4>(nodes.add(1 << level), j) },
                };
                let above = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GT_OQ>(x, node));
                j = _mm256_sub_epi32(_mm256_add_epi32(j, j), above);
            }
            let packed = _mm256_shuffle_epi8(j, low_bytes);
            let mut new =
                _mm_unpacklo_epi32(_mm256_castsi256_si128(packed), _mm256_extracti128_si256::<1>(packed));
            // SAFETY: `i + 8 <= end`, within `codes`.
            unsafe {
                let at = codes.as_mut_ptr().add(i).cast::<__m128i>();
                if keep.is_some() {
                    new = _mm_blendv_epi8(new, keep_code, _mm_cmpeq_epi8(_mm_loadl_epi64(at), keep_code));
                }
                _mm_storel_epi64(at, new);
            }
            i += 8;
        }
        end
    }
}

/// Root mean square of each group, at least [`MIN_SCALE`].
fn rms_scales(weights: &[f32], group: usize) -> Vec<f32> {
    let rms = |g: &[f32]| (g.iter().map(|&v| v * v).sum::<f32>() / group as f32).sqrt().max(MIN_SCALE);
    weights.chunks_exact(group).map(rms).collect()
}

/// Mark the [`SPILL_FRAC`] largest standardized magnitudes with `escape`, and refit the scales to the others.
fn spill(weights: &[f32], group: usize, scales: &mut [f32], escape: u8, codes: &mut [u8]) {
    // Magnitudes of finite values are ordered as their bits are, which sort faster.
    let mut mags = Vec::with_capacity(weights.len());
    for (w, &s) in weights.chunks_exact(group).zip(&*scales) {
        mags.extend(w.iter().map(|&v| (v / s).abs().to_bits()));
    }
    let last = weights.len() - 1;
    let pos = (last as f64 * (1.0 - SPILL_FRAC)).clamp(0.0, last as f64);
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    let (_, &mut lo_bits, above) = mags.select_nth_unstable(lo);
    let lo_v = f32::from_bits(lo_bits);
    let cut = if hi == lo {
        lo_v
    } else {
        let hi_v = above.iter().copied().min().map_or(f32::INFINITY, f32::from_bits);
        lo_v + (hi_v - lo_v) * (pos - lo as f64) as f32
    };
    for ((w, s), c) in weights.chunks_exact(group).zip(scales).zip(codes.chunks_exact_mut(group)) {
        let mut sum_sq = 0.0f32;
        for (&v, c) in w.iter().zip(c) {
            if (v / *s).abs() > cut {
                *c = escape;
            } else {
                sum_sq += v * v;
            }
        }
        *s = (sum_sq / group as f32).sqrt().max(MIN_SCALE);
    }
}

/// Least-squares scale of each group for its codes, rounded to `F16`.
fn fit_scales(weights: &[f32], group: usize, book: &[f32], codes: &[u8], scales: &mut [f32]) {
    // Literals add nothing, as their entry is zero. Products and squares of a rounded entry are exact.
    let mut entries = [(0.0f64, 0.0f64); 256];
    for (e, &b) in entries.iter_mut().zip(book) {
        *e = (f64::from(b), f64::from(b) * f64::from(b));
    }
    let round = |xy: f64, yy: f64| f16::from_f32(((xy / yy.max(1e-12)) as f32).max(MIN_SCALE)).to_f32();
    // Each sum waits for the previous addition, so four groups at a time take as long as one.
    let whole = scales.len() / 4 * 4;
    let (w4, w1) = weights.split_at(whole * group);
    let (c4, c1) = codes.split_at(whole * group);
    let (s4, s1) = scales.split_at_mut(whole);
    for ((w, c), s) in
        w4.chunks_exact(4 * group).zip(c4.chunks_exact(4 * group)).zip(s4.as_chunks_mut::<4>().0)
    {
        let (mut xy, mut yy) = ([0.0f64; 4], [0.0f64; 4]);
        let w: [&[f32]; 4] = std::array::from_fn(|k| &w[k * group..][..group]);
        let c: [&[u8]; 4] = std::array::from_fn(|k| &c[k * group..][..group]);
        for j in 0..group {
            for k in 0..4 {
                let (y, y2) = entries[usize::from(c[k][j])];
                xy[k] += f64::from(w[k][j]) * y;
                yy[k] += y2;
            }
        }
        for k in 0..4 {
            s[k] = round(xy[k], yy[k]);
        }
    }
    for ((w, c), s) in w1.chunks_exact(group).zip(c1.chunks_exact(group)).zip(s1) {
        let (mut xy, mut yy) = (0.0f64, 0.0f64);
        for (&v, &c) in w.iter().zip(c) {
            let (y, y2) = entries[usize::from(c)];
            xy += f64::from(v) * y;
            yy += y2;
        }
        *s = round(xy, yy);
    }
}

/// Fit `weights` (at least one) in groups of `group` to a codebook that starts as `book` (sorted, at most 256
/// entries). With `escape`, code `book.len()` marks literals.
pub(super) fn fit(weights: &[f32], group: usize, mut book: Vec<f32>, escape: bool) -> Fit {
    let levels = book.len();
    assert!((2..=256 - usize::from(escape)).contains(&levels));
    assert!(!weights.is_empty() && weights.len().is_multiple_of(group));
    let mut scales = rms_scales(weights, group);
    let mut codes = vec![0u8; weights.len()];
    let keep = escape.then_some(levels as u8);
    if let Some(code) = keep {
        spill(weights, group, &mut scales, code, &mut codes);
    }

    let block = (BLOCK / group).max(1) * group;
    let mut z = vec![0.0f32; block.min(weights.len())];
    let mut assign = |book: &[f32], scales: &[f32], codes: &mut [u8], each: &mut dyn FnMut(&[u8], &[f32])| {
        let tree = Tree::new(book);
        for ((w, c), s) in
            weights.chunks(block).zip(codes.chunks_mut(block)).zip(scales.chunks(block / group))
        {
            for (((w, c), z), &s) in
                w.chunks_exact(group).zip(c.chunks_exact_mut(group)).zip(z.chunks_exact_mut(group)).zip(s)
            {
                tree.assign(w, s, keep, c, z);
            }
            each(c, &z[..w.len()]);
        }
    };
    for _ in 0..ITERS {
        // Literals are summed too, in an entry that nothing reads.
        let mut bins = [(0.0f64, 0usize); 256];
        assign(&book, &scales, &mut codes, &mut |codes, z| {
            for (&c, &z) in codes.iter().zip(z) {
                let bin = &mut bins[usize::from(c)];
                bin.0 += f64::from(z);
                bin.1 += 1;
            }
        });
        for (b, &(sum, count)) in book.iter_mut().zip(&bins) {
            let mean = if count > 0 { (sum / count as f64) as f32 } else { *b };
            *b = f16::from_f32(mean).to_f32();
        }
        if !book.windows(2).all(|w| w[0] <= w[1]) {
            book.sort_by(f32::total_cmp);
            assign(&book, &scales, &mut codes, &mut |_, _| {});
        }
        fit_scales(weights, group, &book, &codes, &mut scales);
    }
    assign(&book, &scales, &mut codes, &mut |_, _| {});
    Fit { book, scales, codes }
}
