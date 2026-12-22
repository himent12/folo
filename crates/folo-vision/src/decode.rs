//! Decoding raw detection-head outputs into boxes and scores.
//!
//! Head outputs are anchor-major: `reg` is `[A, 4 * reg_max]` (four sides of `reg_max` contiguous bins) and `cls` is
//! `[A, num_classes]` pre-sigmoid logits. Anchors are ordered level by level (row-major within each level), matching
//! [`make_anchors`].

use std::sync::{Arc, Mutex, OnceLock};

use crate::boxes::Xyxy;
use rayon::prelude::*;

/// Anchor count above which decoding runs in parallel.
const PAR_ANCHORS: usize = 4096;

/// One feature-map level of an anchor grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnchorLevel {
    /// Stride in input pixels.
    pub stride: u32,
    /// Feature-map height (cells).
    pub height: usize,
    /// Feature-map width (cells).
    pub width: usize,
    /// Index of this level's first anchor in the concatenated anchor list.
    pub start: usize,
}

/// Anchor points for all levels, concatenated in head order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Anchors {
    /// Anchor centres `(x, y)` in their level's grid units (cell centres are at `i + offset`).
    pub points: Vec<[f32; 2]>,
    /// Stride of each anchor, in input pixels.
    pub strides: Vec<f32>,
    /// Per-level grid descriptions.
    pub levels: Vec<AnchorLevel>,
    /// Input pixels removed from each side of a predicted box before suppression.
    pub dfl_margin: u32,
}

impl Anchors {
    /// Number of anchors.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether there are no anchors.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Anchor `i`'s centre in input pixels.
    #[inline]
    pub fn point_px(&self, i: usize) -> [f32; 2] {
        let s = self.strides[i];
        [self.points[i][0] * s, self.points[i][1] * s]
    }

    /// All anchor centres in input pixels.
    pub fn points_px(&self) -> Vec<[f32; 2]> {
        (0..self.len()).map(|i| self.point_px(i)).collect()
    }

    /// Returns `Some(offset)` when every anchor point and stride across all levels matches the uniform grid
    /// `[x + offset, y + offset]` with level stride `l.stride as f32` (zero heap allocation); returns `None` for
    /// custom or mutated tables.
    pub(crate) fn is_uniform_grid(&self) -> Option<f32> {
        if self.levels.is_empty() || self.points.is_empty() || self.points.len() != self.strides.len() {
            return None;
        }
        let [ox, oy] = self.points[0];
        if !ox.is_finite() || ox.to_bits() != oy.to_bits() {
            return None;
        }
        let offset = ox;
        let mut expected_start = 0usize;
        for l in &self.levels {
            if l.start != expected_start || l.stride == 0 || l.height == 0 || l.width == 0 {
                return None;
            }
            let hw = l.height.checked_mul(l.width)?;
            let end = expected_start.checked_add(hw)?;
            if end > self.points.len() {
                return None;
            }
            let sf_bits = (l.stride as f32).to_bits();
            let pts = &self.points[expected_start..end];
            let sts = &self.strides[expected_start..end];
            let mut idx = 0usize;
            for y in 0..l.height {
                let fy_bits = (y as f32 + offset).to_bits();
                for x in 0..l.width {
                    let p = pts[idx];
                    if p[0].to_bits() != (x as f32 + offset).to_bits()
                        || p[1].to_bits() != fy_bits
                        || sts[idx].to_bits() != sf_bits
                    {
                        return None;
                    }
                    idx += 1;
                }
            }
            expected_start = end;
        }
        (expected_start == self.points.len()).then_some(offset)
    }
}

const ANCHOR_CACHE_CAP: usize = 16;
/// Maximum total heap bytes retained across all cached [`Anchors`] tables (16 MiB).
const ANCHOR_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;
/// Maximum heap bytes for any single cached [`Anchors`] table (4 MiB); larger tables bypass the cache.
const ANCHOR_CACHE_MAX_ENTRY_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
struct AnchorCacheKey {
    h: u32,
    w: u32,
    offset_bits: u32,
    n_strides: u8,
    strides: [u32; 4],
}

type AnchorCacheEntry = (AnchorCacheKey, Arc<Anchors>, usize);

struct AnchorCache {
    entries: Vec<AnchorCacheEntry>,
    total_bytes: usize,
}

fn anchor_cache() -> &'static Mutex<AnchorCache> {
    static CACHE: OnceLock<Mutex<AnchorCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(AnchorCache { entries: Vec::with_capacity(ANCHOR_CACHE_CAP), total_bytes: 0 })
    })
}

#[inline]
fn anchors_heap_bytes(total_anchors: usize, n_levels: usize) -> usize {
    total_anchors
        .saturating_mul(size_of::<[f32; 2]>() + size_of::<f32>())
        .saturating_add(n_levels.saturating_mul(size_of::<AnchorLevel>()))
}

fn build_anchors_uncached(imgsz_h: u32, imgsz_w: u32, strides: &[u32], offset: f32) -> Anchors {
    let mut total = 0usize;
    for &s in strides {
        assert!(s > 0, "make_anchors: zero stride");
        total += imgsz_h.div_ceil(s) as usize * imgsz_w.div_ceil(s) as usize;
    }
    let mut a = Anchors {
        points: Vec::with_capacity(total),
        strides: Vec::with_capacity(total),
        levels: Vec::with_capacity(strides.len()),
        dfl_margin: 0,
    };
    for &s in strides {
        let (h, w) = (imgsz_h.div_ceil(s) as usize, imgsz_w.div_ceil(s) as usize);
        a.levels.push(AnchorLevel { stride: s, height: h, width: w, start: a.points.len() });
        let sf = s as f32;
        for y in 0..h {
            let fy = y as f32 + offset;
            for x in 0..w {
                a.points.push([x as f32 + offset, fy]);
                a.strides.push(sf);
            }
        }
    }
    a
}

/// Anchor points for an `imgsz_h x imgsz_w` input and the given strides (Ultralytics `make_anchors`).
pub fn make_anchors(imgsz_h: u32, imgsz_w: u32, strides: &[u32], offset: f32) -> Anchors {
    if strides.len() <= 4 && !strides.is_empty() && strides.iter().all(|&s| s > 0) {
        let mut total = 0usize;
        for &s in strides {
            let hw = (imgsz_h.div_ceil(s) as usize).saturating_mul(imgsz_w.div_ceil(s) as usize);
            total = total.saturating_add(hw);
        }
        let entry_bytes = anchors_heap_bytes(total, strides.len());
        if entry_bytes <= ANCHOR_CACHE_MAX_ENTRY_BYTES {
            let mut padded = [0u32; 4];
            padded[..strides.len()].copy_from_slice(strides);
            let key = AnchorCacheKey {
                h: imgsz_h,
                w: imgsz_w,
                offset_bits: offset.to_bits(),
                n_strides: strides.len() as u8,
                strides: padded,
            };
            if let Some(hit) = {
                let guard = anchor_cache().lock().unwrap_or_else(|p| p.into_inner());
                guard.entries.iter().find(|(k, _, _)| *k == key).map(|(_, v, _)| Arc::clone(v))
            } {
                return (*hit).clone();
            }
            let built = build_anchors_uncached(imgsz_h, imgsz_w, strides, offset);
            let cached = Arc::new(built.clone());
            let mut guard = anchor_cache().lock().unwrap_or_else(|p| p.into_inner());
            if !guard.entries.iter().any(|(k, _, _)| *k == key) {
                while !guard.entries.is_empty()
                    && (guard.entries.len() >= ANCHOR_CACHE_CAP
                        || guard.total_bytes.saturating_add(entry_bytes) > ANCHOR_CACHE_MAX_BYTES)
                {
                    let (_, _, evicted) = guard.entries.remove(0);
                    guard.total_bytes -= evicted;
                }
                guard.total_bytes += entry_bytes;
                guard.entries.push((key, cached, entry_bytes));
            }
            return built;
        }
    }
    build_anchors_uncached(imgsz_h, imgsz_w, strides, offset)
}

/// 2×8 AVX2 fast path for `reg_max == 16` DFL softmax statistics (degree-5 minimax `exp`, no libm calls).
#[cfg(target_arch = "x86_64")]
mod avx2_16 {
    use std::arch::x86_64::*;

    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    const EXP5: [f32; 5] = [9.999_997e-1, 4.999_915e-1, 1.666_763_6e-1, 4.189_795_3e-2, 8.290_312e-3];
    const EXP_MAGIC: f32 = 12_582_912.0;
    const EXP_MAGIC_BITS: i32 = 0x4B40_0000;
    const RECIP_MAGIC: i32 = 0x7EF3_11C3u32 as i32;

    /// Vectorised `x / (1 + exp(-x))` on eight lanes (AVX2 + FMA, degree-5 minimax `exp(-|x|)` +
    /// 2-step Newton-Raphson reciprocal on `[1, 2]`, max relative error `<= 5e-7` on finite inputs;
    /// matches scalar `x / (1 + (-x).exp())` on `±0.0`, `+inf`, `-inf` (`NaN`), and `NaN`).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) unsafe fn silu8_fma(x: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        let zero = _mm256_setzero_ps();
        let magic = _mm256_set1_ps(EXP_MAGIC);
        let abs_x = _mm256_andnot_ps(_mm256_set1_ps(-0.0), x);
        let t = _mm256_max_ps(_mm256_sub_ps(zero, abs_x), _mm256_set1_ps(-104.0));
        let z = _mm256_fmadd_ps(t, _mm256_set1_ps(LOG2E), magic);
        let n = _mm256_sub_ps(z, magic);
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(LN2_LO), _mm256_fnmadd_ps(n, _mm256_set1_ps(LN2_HI), t));
        let mut p = _mm256_set1_ps(EXP5[4]);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP5[3]));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP5[2]));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP5[1]));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP5[0]));
        let y = _mm256_fmadd_ps(p, r, one);
        let ni = _mm256_sub_epi32(_mm256_castps_si256(z), _mm256_set1_epi32(EXP_MAGIC_BITS));
        let n1 = _mm256_srai_epi32::<1>(ni);
        let n2 = _mm256_sub_epi32(ni, n1);
        let bias = _mm256_set1_epi32(127);
        let s1 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(n1, bias)));
        let s2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(n2, bias)));
        let e = _mm256_mul_ps(_mm256_mul_ps(y, s1), s2);
        let d = _mm256_add_ps(one, e);
        let r0 =
            _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_set1_epi32(RECIP_MAGIC), _mm256_castps_si256(d)));
        let e0 = _mm256_fnmadd_ps(d, r0, one);
        let u = _mm256_fmadd_ps(r0, e0, r0);
        let e2 = _mm256_mul_ps(e0, e0);
        let rec = _mm256_fmadd_ps(u, _mm256_fmadd_ps(e2, e2, e2), u);
        let ge0 = _mm256_cmp_ps::<_CMP_GE_OQ>(x, zero);
        let sig = _mm256_blendv_ps(_mm256_mul_ps(e, rec), rec, ge0);
        _mm256_mul_ps(x, sig)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hmax8(v: __m256) -> f32 {
        let m4 = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2)))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum8(v: __m256) -> f32 {
        let s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2)))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn dot16(a0: __m256, a1: __m256, b0: __m256, b1: __m256) -> f32 {
        unsafe { hsum8(_mm256_add_ps(_mm256_mul_ps(a0, b0), _mm256_mul_ps(a1, b1))) }
    }

    /// Vectorised `exp(u)` for `u <= 0` already clamped to `>= -104.0` (degree-5 minimax, max rel err `9.5e-8`).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn exp_neg8(uc: __m256) -> __m256 {
        let magic = _mm256_set1_ps(EXP_MAGIC);
        let z = _mm256_add_ps(_mm256_mul_ps(uc, _mm256_set1_ps(LOG2E)), magic);
        let n = _mm256_sub_ps(z, magic);
        let r = _mm256_sub_ps(
            _mm256_sub_ps(uc, _mm256_mul_ps(n, _mm256_set1_ps(LN2_HI))),
            _mm256_mul_ps(n, _mm256_set1_ps(LN2_LO)),
        );
        let mut p = _mm256_set1_ps(EXP5[4]);
        for &c in EXP5[..4].iter().rev() {
            p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(c));
        }
        let y = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0));
        let ni = _mm256_sub_epi32(_mm256_castps_si256(z), _mm256_set1_epi32(EXP_MAGIC_BITS));
        let n1 = _mm256_srai_epi32::<1>(ni);
        let bias = _mm256_set1_epi32(127);
        let scale = |k| _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(k, bias)));
        _mm256_mul_ps(_mm256_mul_ps(y, scale(n1)), scale(_mm256_sub_epi32(ni, n1)))
    }

    /// Shared 16-bin softmax prologue returning `(uc0, uc1, p0, p1, z, e)` for finite non-NaN logits.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn base(logits: &[f32; 16]) -> Option<(__m256, __m256, __m256, __m256, f32, f32)> {
        let ptr = logits.as_ptr();
        let (v0, v1) = unsafe { (_mm256_loadu_ps(ptr), _mm256_loadu_ps(ptr.add(8))) };
        if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v1)) != 0 {
            return None;
        }
        let m = unsafe { hmax8(_mm256_max_ps(v0, v1)) };
        if !m.is_finite() {
            return None;
        }
        let (vm, floor) = (_mm256_set1_ps(m), _mm256_set1_ps(-104.0));
        let uc0 = _mm256_max_ps(_mm256_sub_ps(v0, vm), floor);
        let uc1 = _mm256_max_ps(_mm256_sub_ps(v1, vm), floor);
        let (p0, p1) = unsafe { (exp_neg8(uc0), exp_neg8(uc1)) };
        let k0 = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
        let k1 = _mm256_setr_ps(8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0);
        let z = unsafe { hsum8(_mm256_add_ps(p0, p1)) };
        let e = unsafe { dot16(p0, p1, k0, k1) };
        Some((uc0, uc1, p0, p1, z, e))
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn expectation(logits: &[f32; 16]) -> Option<f32> {
        let (_, _, _, _, z, e) = unsafe { base(logits)? };
        Some(e / z)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mean_var16(p0: __m256, p1: __m256, z: f32, e: f32) -> (f32, f32) {
        let k0_sq = _mm256_setr_ps(0.0, 1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 49.0);
        let k1_sq = _mm256_setr_ps(64.0, 81.0, 100.0, 121.0, 144.0, 169.0, 196.0, 225.0);
        let e2 = unsafe { dot16(p0, p1, k0_sq, k1_sq) };
        let mean = e / z;
        (mean, (e2 / z - mean * mean).max(0.0))
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn moments(logits: &[f32; 16]) -> Option<(f32, f32)> {
        let (_, _, p0, p1, z, e) = unsafe { base(logits)? };
        Some(unsafe { mean_var16(p0, p1, z, e) })
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn moments_and_entropy(logits: &[f32; 16]) -> Option<(f32, f32, f32)> {
        let (uc0, uc1, p0, p1, z, e) = unsafe { base(logits)? };
        let (mean, var) = unsafe { mean_var16(p0, p1, z, e) };
        let su = unsafe { dot16(p0, p1, uc0, uc1) };
        let raw_ent = z.ln() - su / z;
        let ent = if raw_ent.is_finite() { raw_ent.max(0.0) } else { f32::NAN };
        Some((mean, var, ent))
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) use avx2_16::silu8_fma;

/// `sum_i i * softmax(logits)_i`, computed stably (max-subtracted). `0` for an empty slice.
#[inline]
pub fn softmax_expectation(logits: &[f32]) -> f32 {
    if logits.is_empty() {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    if let Ok(arr) = <&[f32; 16]>::try_from(logits)
        && std::is_x86_feature_detected!("avx2")
        && let Some(v) = unsafe { avx2_16::expectation(arr) }
    {
        return v;
    }
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (mut z, mut e) = (0.0f32, 0.0f32);
    for (i, &l) in logits.iter().enumerate() {
        let p = (l - m).exp();
        z += p;
        e += p * i as f32;
    }
    e / z
}

/// Mean and variance (in bins and bins²) of `softmax(logits)`, computed stably. `(0, 0)` for empty.
#[inline]
pub fn softmax_moments(logits: &[f32]) -> (f32, f32) {
    if logits.is_empty() {
        return (0.0, 0.0);
    }
    #[cfg(target_arch = "x86_64")]
    if let Ok(arr) = <&[f32; 16]>::try_from(logits)
        && std::is_x86_feature_detected!("avx2")
        && let Some(v) = unsafe { avx2_16::moments(arr) }
    {
        return v;
    }
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (mut z, mut e, mut e2) = (0.0f32, 0.0f32, 0.0f32);
    for (i, &l) in logits.iter().enumerate() {
        let (p, k) = ((l - m).exp(), i as f32);
        z += p;
        e += p * k;
        e2 += p * k * k;
    }
    let mean = e / z;
    (mean, (e2 / z - mean * mean).max(0.0))
}

#[inline]
fn scalar_moments_and_entropy(logits: &[f32]) -> (f32, f32, f32) {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (mut z, mut e, mut e2, mut su) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (i, &l) in logits.iter().enumerate() {
        let u = l - m;
        let (p, k) = (u.exp(), i as f32);
        z += p;
        e += p * k;
        e2 += p * k * k;
        if p > 0.0 {
            su += p * u;
        }
    }
    let mean = e / z;
    let raw_ent = z.ln() - su / z;
    let ent = if raw_ent.is_finite() { raw_ent.max(0.0) } else { f32::NAN };
    (mean, (e2 / z - mean * mean).max(0.0), ent)
}

/// Mean, variance (in bins and bins²) and Shannon entropy (nats, `>= 0`) of `softmax(logits)`.
/// `(mean, var)` is bit-for-bit identical to [`softmax_moments`]; `(0, 0, 0)` for empty.
#[inline]
pub fn softmax_moments_and_entropy(logits: &[f32]) -> (f32, f32, f32) {
    if logits.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    #[cfg(target_arch = "x86_64")]
    if let Ok(arr) = <&[f32; 16]>::try_from(logits)
        && std::is_x86_feature_detected!("avx2")
        && let Some(v) = unsafe { avx2_16::moments_and_entropy(arr) }
    {
        return v;
    }
    scalar_moments_and_entropy(logits)
}

#[inline]
fn excess_var(mean: f32, var: f32) -> f32 {
    let f = mean - mean.floor();
    (var - f * (1.0 - f)).max(0.0)
}

/// Side precision `1 / (stride² · (max(var − f·(1 − f), 0) + ε))` for DFL evidence fusion (docs/MODEL.md §9.4).
#[inline]
pub fn side_precision(mean: f32, var: f32, stride: f32) -> f32 {
    if !mean.is_finite() || !var.is_finite() || !stride.is_finite() || stride <= 0.0 {
        return 0.0;
    }
    1.0 / (stride * stride * (excess_var(mean, var) + crate::fusion::DFL_FUSION_EPS))
}

/// Scale-free DFL bin precision `1 / (max(var − f·(1 − f), 0) + ε)` (in bins⁻²), used by `ScoreRule::DflConsensus`.
#[inline]
pub fn bin_precision(mean: f32, var: f32) -> f32 {
    if !mean.is_finite() || !var.is_finite() {
        return 0.0;
    }
    1.0 / (excess_var(mean, var) + crate::fusion::DFL_FUSION_EPS)
}

/// The four [`side_precision`]s (`l, t, r, b`) of one anchor from its `4 * reg_max` DFL logits at `stride`.
pub fn side_precisions(row: &[f32], reg_max: usize, stride: f32) -> [f32; 4] {
    std::array::from_fn(|s| {
        let (m, v) = softmax_moments(&row[s * reg_max..(s + 1) * reg_max]);
        side_precision(m, v, stride)
    })
}

/// The four [`bin_precision`]s (`l, t, r, b`) of one anchor from its `4 * reg_max` DFL logits, in bins⁻².
pub fn bin_precisions(row: &[f32], reg_max: usize) -> [f32; 4] {
    std::array::from_fn(|s| {
        let (m, v) = softmax_moments(&row[s * reg_max..(s + 1) * reg_max]);
        bin_precision(m, v)
    })
}

/// Mean 4-side Shannon entropy (nats) of one anchor from its `4 * reg_max` DFL logits.
pub fn dfl_entropy(row: &[f32], reg_max: usize) -> f32 {
    if reg_max == 0 {
        return 0.0;
    }
    0.25 * (0..4).map(|s| softmax_moments_and_entropy(&row[s * reg_max..(s + 1) * reg_max]).2).sum::<f32>()
}

/// DFL decode: `reg` `[A, 4 * reg_max]` → `out` `[A, 4]` `ltrb` distances in stride units.
///
/// # Panics
/// If `reg_max == 0`, `reg.len()` is not a multiple of `4 * reg_max`, or `out.len() != 4 * A`.
pub fn dfl_decode_into(reg: &[f32], reg_max: usize, out: &mut [f32]) {
    assert!(reg_max > 0, "dfl_decode: reg_max must be > 0");
    assert_eq!(reg.len() % (4 * reg_max), 0, "dfl_decode: reg must be [A, 4 * reg_max]");
    assert_eq!(out.len(), reg.len() / reg_max, "dfl_decode: out must be [A, 4]");
    let row = |(r, o): (&[f32], &mut [f32; 4])| {
        for (s, o) in o.iter_mut().enumerate() {
            *o = softmax_expectation(&r[s * reg_max..(s + 1) * reg_max]);
        }
    };
    if reg.len() / (4 * reg_max) >= PAR_ANCHORS {
        reg.par_chunks_exact(4 * reg_max).zip(out.as_chunks_mut::<4>().0.par_iter_mut()).for_each(row);
    } else {
        reg.chunks_exact(4 * reg_max).zip(out.as_chunks_mut::<4>().0.iter_mut()).for_each(row);
    }
}

/// `ltrb` distances around `anchor` → box, in the same units as the inputs.
#[inline]
pub fn dist2bbox(ltrb: [f32; 4], anchor: [f32; 2]) -> Xyxy {
    Xyxy::new(anchor[0] - ltrb[0], anchor[1] - ltrb[1], anchor[0] + ltrb[2], anchor[1] + ltrb[3])
}

/// Box → `ltrb` distances from `anchor`, in the same units as the inputs (unclamped inverse of [`dist2bbox`]).
#[inline]
pub fn bbox2dist(anchor: [f32; 2], b: &Xyxy) -> [f32; 4] {
    [anchor[0] - b.x1, anchor[1] - b.y1, b.x2 - anchor[0], b.y2 - anchor[1]]
}

/// Decode DFL logits `[A, 4 * reg_max]` into boxes in input pixels.
///
/// # Panics
/// If `reg.len() != anchors.len() * 4 * reg_max`.
pub fn decode_boxes(reg: &[f32], anchors: &Anchors, reg_max: usize) -> Vec<Xyxy> {
    assert_eq!(reg.len(), anchors.len() * 4 * reg_max, "decode_boxes: reg must be [A, 4 * reg_max]");
    let one = |i: usize, r: &[f32]| {
        let d = std::array::from_fn(|s| softmax_expectation(&r[s * reg_max..(s + 1) * reg_max]));
        let s = anchors.strides[i];
        dist2bbox(d, anchors.points[i]).scale(s, s).remove_dfl_margin(anchors.dfl_margin)
    };
    if anchors.len() >= PAR_ANCHORS {
        reg.par_chunks_exact(4 * reg_max).enumerate().map(|(i, r)| one(i, r)).collect()
    } else {
        reg.chunks_exact(4 * reg_max).enumerate().map(|(i, r)| one(i, r)).collect()
    }
}

/// Logistic sigmoid.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Elementwise sigmoid of class logits.
pub fn sigmoid_all(logits: &[f32]) -> Vec<f32> {
    if logits.len() >= PAR_ANCHORS * 16 {
        logits.par_iter().map(|&x| sigmoid(x)).collect()
    } else {
        logits.iter().map(|&x| sigmoid(x)).collect()
    }
}

/// Decode one image's raw head outputs into pixel boxes and post-sigmoid class scores `[A, num_classes]`.
///
/// # Panics
/// If the shapes do not match `anchors.len()`.
pub fn decode_head(
    reg: &[f32],
    cls_logits: &[f32],
    anchors: &Anchors,
    reg_max: usize,
    num_classes: usize,
) -> (Vec<Xyxy>, Vec<f32>) {
    assert_eq!(cls_logits.len(), anchors.len() * num_classes, "decode_head: cls must be [A, num_classes]");
    (decode_boxes(reg, anchors, reg_max), sigmoid_all(cls_logits))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchors_640_and_rect() {
        let a = make_anchors(640, 640, &[8, 16, 32], 0.5);
        let lvls: Vec<_> = a.levels.iter().map(|l| (l.height, l.start)).collect();
        assert_eq!((a.len(), lvls), (8400, vec![(80, 0), (40, 6400), (20, 8000)]));
        assert_eq!((a.points[0], a.points[1], a.points[80]), ([0.5, 0.5], [1.5, 0.5], [0.5, 1.5]));
        assert_eq!((a.point_px(6400), a.point_px(8399)), ([8.0, 8.0], [624.0, 624.0]));
        let r = make_anchors(384, 640, &[8, 16, 32], 0.5);
        let l2 = AnchorLevel { stride: 32, height: 12, width: 20, start: 4800 };
        assert_eq!((r.len(), r.levels[2], r.point_px(4820)), (5040, l2, [16.0, 48.0]));
        let c = make_anchors(100, 50, &[32], 0.5);
        assert_eq!((c.levels[0].height, c.levels[0].width), (4, 2));
        assert_eq!(a.is_uniform_grid(), Some(0.5));
        // Repeated call hits cache and matches uncached build bit for bit.
        assert_eq!(
            make_anchors(640, 640, &[8, 16, 32], 0.5),
            build_anchors_uncached(640, 640, &[8, 16, 32], 0.5)
        );
        // Manually constructed identical Anchors compares equal and validates as uniform.
        let manual = Anchors {
            points: a.points.clone(),
            strides: a.strides.clone(),
            levels: a.levels.clone(),
            dfl_margin: 0,
        };
        assert_eq!(manual, a);
        assert_eq!(manual.is_uniform_grid(), Some(0.5));
        // Mutating either a boundary or an interior point/stride invalidates `is_uniform_grid()`.
        for mutate in [
            (|t: &mut Anchors| t.points[0] = [0.25, 0.5]) as fn(&mut Anchors),
            |t| t.points[5][0] += 0.25,
            |t| t.strides[5] = 4.0,
        ] {
            let mut m = make_anchors(64, 64, &[8, 16], 0.5);
            mutate(&mut m);
            assert_eq!(m.is_uniform_grid(), None);
        }
        // Oversized table (> 4 MiB) bypasses the cache without increasing retained bytes past budget.
        let huge = make_anchors(600, 600, &[1], 0.5); // 360,000 * 12 = 4.32 MiB > 4 MiB
        assert_eq!(huge.len(), 360_000);
        let guard = anchor_cache().lock().unwrap_or_else(|p| p.into_inner());
        assert!(guard.total_bytes <= ANCHOR_CACHE_MAX_BYTES);
        assert!(!guard.entries.iter().any(|(k, _, _)| k.h == 600 && k.w == 600 && k.strides[0] == 1));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn silu8_fma_handles_extremes_and_specials() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        let cases: [[f32; 8]; 2] = [
            [-104.0, -88.7, -0.0, 0.0, -1e38, 1e38, f32::INFINITY, f32::NEG_INFINITY],
            [f32::NAN, -20.0, -4.5, -0.5, 0.5, 4.5, 20.0, 104.0],
        ];
        for inp in cases {
            let mut got = [0f32; 8];
            unsafe {
                let v = std::arch::x86_64::_mm256_loadu_ps(inp.as_ptr());
                let y = silu8_fma(v);
                std::arch::x86_64::_mm256_storeu_ps(got.as_mut_ptr(), y);
            }
            for (&x, &y) in inp.iter().zip(&got) {
                let exact = x / (1.0 + (-x).exp());
                if exact.is_nan() {
                    assert!(y.is_nan(), "x={x}: expected NaN, got {y}");
                } else if exact.is_infinite() {
                    assert_eq!(y.to_bits(), exact.to_bits(), "x={x}: {y} vs {exact}");
                } else if x == 0.0 {
                    assert_eq!(y.to_bits(), x.to_bits(), "x={x:?}: sign of zero must match");
                } else {
                    let tol = 5e-7 * exact.abs() + 1e-36;
                    assert!((y - exact).abs() <= tol, "x={x}: got {y} vs exact {exact}");
                }
            }
        }
    }

    #[test]
    fn softmax_expectation_moments_and_entropy() {
        let cases = [(&[0.0; 4][..], 1.5), (&[-100., -100., 100., -100.], 2.0), (&[0., 1e4, 0., 1e4], 2.0)];
        assert!(cases.iter().all(|&(inp, w)| (softmax_expectation(inp) - w).abs() < 1e-6));
        assert_eq!((softmax_expectation(&[]), softmax_moments_and_entropy(&[])), (0.0, (0.0, 0.0, 0.0)));

        let ((m, v, h), (m0, v0)) = (softmax_moments_and_entropy(&[0.0; 16]), softmax_moments(&[0.0; 16]));
        assert_eq!((m.to_bits(), v.to_bits()), (m0.to_bits(), v0.to_bits()));
        assert!((h - 16f32.ln()).abs() < 1e-5);
        let one_hot = [f32::NEG_INFINITY, 10.0, f32::NEG_INFINITY, f32::NEG_INFINITY];
        assert_eq!(softmax_moments_and_entropy(&one_hot), (1.0, 0.0, 0.0));
        let (m2, v2, h2) = softmax_moments_and_entropy(&[0.0, 1e4, 0.0, 1e4]);
        assert!((m2 - 2.0).abs() < 1e-6 && (v2 - 1.0).abs() < 1e-5 && (h2 - 2f32.ln()).abs() < 1e-5);
        let bads: [&[f32]; 3] = [&[f32::NAN; 4], &[f32::INFINITY, 0., 0., 0.], &[f32::NEG_INFINITY; 4]];
        assert!(bads.iter().all(|b| softmax_moments_and_entropy(b).2.is_nan()));
        let mut row = vec![-100.0f32; 16];
        row[0..4].fill(0.0);
        (row[4], row[8], row[12]) = (100.0, 100.0, 100.0);
        assert!((dfl_entropy(&row, 4) - 0.25 * 4f32.ln()).abs() < 1e-5);
    }

    #[test]
    fn decode_round_trip_and_avx2_parity() {
        let (a, reg_max) = (make_anchors(64, 64, &[8, 16], 0.5), 16);
        let mut reg = vec![-50.0f32; a.len() * 4 * reg_max];
        for i in 0..a.len() {
            for k in 0..4 {
                reg[i * 4 * reg_max + k * reg_max + (i + k) % reg_max] = 50.0;
            }
        }
        let boxes = decode_boxes(&reg, &a, reg_max);
        let mut ltrb = vec![0.0; a.len() * 4];
        dfl_decode_into(&reg, reg_max, &mut ltrb);
        for i in 0..a.len() {
            let d = bbox2dist(a.point_px(i), &boxes[i]);
            for k in 0..4 {
                let w = ((i + k) % reg_max) as f32;
                assert!((ltrb[i * 4 + k] - w).abs() < 1e-5 && (d[k] - w * a.strides[i]).abs() < 1e-3);
            }
        }
        let (bx, sc) = decode_head(&reg, &vec![0.0; a.len() * 3], &a, reg_max, 3);
        assert!(bx == boxes && sc.iter().all(|&s| s == 0.5));

        let mut s = 0x1234_5678u64;
        for case in 0..200 {
            let mut logits = [0.0f32; 16];
            let scale = if case % 5 == 0 { 80.0 } else { 8.0 };
            for x in &mut logits {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *x = ((((s >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0) * scale;
            }
            if case == 10 {
                (logits[0], logits[15]) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            }
            let (rm, rv, rh) = scalar_moments_and_entropy(&logits);
            let gm = softmax_expectation(&logits);
            let ((gm2, gv2), (gm3, gv3, gh3)) =
                (softmax_moments(&logits), softmax_moments_and_entropy(&logits));
            assert_eq!((gm2.to_bits(), gv2.to_bits()), (gm3.to_bits(), gv3.to_bits()));
            assert!((gm - rm).abs() <= 1e-5 && (gm2 - rm).abs() <= 1e-5);
            assert!((gv2 - rv).abs() <= 1e-4 && (gh3 - rh).abs() <= 2e-5);
        }
        let mut inf16 = [0.0f32; 16];
        inf16[7] = f32::INFINITY;
        let bad16 = [[f32::NAN; 16], inf16, [f32::NEG_INFINITY; 16]];
        assert!(bad16.iter().all(|b| softmax_moments_and_entropy(b).2.is_nan()));
    }
}
