//! Single-output-buffer inference for conditioned normalizations. Reductions
//! are identical to the LayerNorm used by the composite CPU paths.

use super::ln_row_stats;
use crate::cpu::{
    CHUNK, PAR_MIN, alloc_uninit, elementwise::bias_act_inplace, recycle, run_par_chunks, snapshots_f32,
};
use crate::{DType, Result, Tensor, UnaryOp};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

fn eligible(t: &Tensor) -> bool {
    t.device().is_cpu() && t.dtype() == DType::F32
}

// Tensor versions advance *before* a writer waits for its lock. A marker
// in the per-storage derived cache is cleared under the exclusive lock,
// including on unversioned writes. Holding the Arc prevents address reuse.
// Eviction by a competing cached operation merely selects the fallback.
struct Generation;

fn generation(x: &Tensor) -> Option<Arc<Generation>> {
    let _guard = x.cell().try_read()?;
    Some(x.cell().derived().get_or_make(0, || Generation))
}

// A worker releases its read guard before reductions can schedule nested
// Rayon work. Never wait on a writer suspended in the same pool.
fn copy_tile(x: &Tensor, start: usize, dst: &mut [f32]) -> Option<()> {
    let guard = x.cell().try_read()?;
    let values = guard.as_cpu("conditioned").ok()?.as_f32("conditioned").ok()?;
    dst.copy_from_slice(values.get(start..start.checked_add(dst.len())?)?);
    Some(())
}

// Read contiguous tiles on the worker which consumes them. Strided inputs
// use the serial gather. Reject mixed versions, including aliased coefficients.
fn transform(
    x: &Tensor,
    stamp: &Arc<Generation>,
    d: usize,
    eps: f32,
    apply: impl Fn(usize, &mut [f32], f32, f32) + Sync,
) -> Result<Option<Tensor>> {
    let inv_d = 1. / d as f32;
    let rows = (CHUNK / d).max(1);
    let source = x.layout().contiguous_range();
    let mut y = if source.is_some() {
        alloc_uninit(x.numel())
    } else {
        let [input] = snapshots_f32([x], "conditioned")?;
        input.into_vec()
    };
    let failed = AtomicBool::new(false);
    let parallel = y.len() >= PAR_MIN;
    run_par_chunks(&mut y, rows * d, parallel, |i, chunk| {
        if let Some(range) = &source
            && copy_tile(x, range.start + i * rows * d, chunk).is_none()
        {
            chunk.fill(0.);
            failed.store(true, Ordering::Relaxed);
            return;
        }
        for (j, out) in chunk.chunks_exact_mut(d).enumerate() {
            let r = i * rows + j;
            let (mean, inv) = ln_row_stats(out, inv_d, eps);
            apply(r, out, mean, inv);
        }
    });
    if failed.load(Ordering::Relaxed) || generation(x).is_none_or(|last| !Arc::ptr_eq(stamp, &last)) {
        recycle(y);
        return Ok(None);
    }
    Tensor::from_vec(y, x.dims()).map(Some)
}

/// Shared strictly non-FMA norm+affine+optional-FiLM body for AVX-512F and AVX2.
#[cfg(target_arch = "x86_64")]
macro_rules! norm_affine_vec {
    ($v:expr, $vm:expr, $vi:expr, $vg:expr, $vb:expr, $vs:expr, $vt:expr, $film:expr; add: $add:ident, sub: $sub:ident, mul: $mul:ident) => {{
        let mut z = $add($mul($mul($sub($v, $vm), $vi), $vg), $vb);
        if $film {
            z = $add($mul(z, $vs), $vt);
        }
        z
    }};
}

/// Shared strictly non-FMA AdaLN row update for AVX-512F (`16` lanes) and AVX2 (`8` lanes).
#[cfg(target_arch = "x86_64")]
macro_rules! adaln_row_simd {
    ($out:expr, $s:expr, $t:expr, $mean:expr, $inv:expr; lanes: $L:literal, unroll: [$(($r:ident, $off:literal)),+], splat: $splat:ident, load: $load:ident, store: $store:ident, add: $add:ident, sub: $sub:ident, mul: $mul:ident) => {{
        let n = $out.len();
        assert!($s.len() == n && $t.len() == n);
        let (vm, vi, one) = ($splat($mean), $splat($inv), $splat(1.0));
        let (dp, sp, tp) = ($out.as_mut_ptr(), $s.as_ptr(), $t.as_ptr());
        macro_rules! eval {
            ($o:expr) => {
                $add(
                    $mul($mul($sub($load(dp.add($o)), vm), vi), $add(one, $load(sp.add($o)))),
                    $load(tp.add($o)),
                )
            };
        }
        let mut i = 0usize;
        // SAFETY: lengths asserted equal above; loop checks bounds.
        unsafe {
            while i + 32 <= n {
                let ($($r,)+) = ($(eval!(i + $off),)+);
                $($store(dp.add(i + $off), $r);)+
                i += 32;
            }
            while i + $L <= n {
                let r = eval!(i);
                $store(dp.add(i), r);
                i += $L;
            }
        }
        for k in i..n {
            $out[k] = (($out[k] - $mean) * $inv) * (1. + $s[k]) + $t[k];
        }
    }};
}

/// Single-pass 16-wide AVX-512F channel plane update: normalize, apply affine + optional FiLM, and GELU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn group_gelu_plane_avx512<const HAS_FILM: bool>(
    dst: &mut [f32],
    mean: f32,
    inv: f32,
    gain: f32,
    bias: f32,
    scale: f32,
    shift: f32,
) {
    use std::arch::x86_64::*;
    let (vm, vi, vg, vb) =
        (_mm512_set1_ps(mean), _mm512_set1_ps(inv), _mm512_set1_ps(gain), _mm512_set1_ps(bias));
    let (vs, vt) = if HAS_FILM {
        (_mm512_set1_ps(scale), _mm512_set1_ps(shift))
    } else {
        (_mm512_setzero_ps(), _mm512_setzero_ps())
    };
    macro_rules! eval16 {
        ($v:expr) => {
            crate::cpu::elementwise::gelu16(norm_affine_vec!($v, vm, vi, vg, vb, vs, vt, HAS_FILM; add: _mm512_add_ps, sub: _mm512_sub_ps, mul: _mm512_mul_ps))
        };
    }
    let (n, dp, mut i) = (dst.len(), dst.as_mut_ptr(), 0usize);
    // SAFETY: loop bounds ensure `i + 32 <= n` or `i + 16 <= n`.
    unsafe {
        while i + 32 <= n {
            let (r0, r1) = (eval16!(_mm512_loadu_ps(dp.add(i))), eval16!(_mm512_loadu_ps(dp.add(i + 16))));
            _mm512_storeu_ps(dp.add(i), r0);
            _mm512_storeu_ps(dp.add(i + 16), r1);
            i += 32;
        }
        if i + 16 <= n {
            let r0 = eval16!(_mm512_loadu_ps(dp.add(i)));
            _mm512_storeu_ps(dp.add(i), r0);
            i += 16;
        }
    }
    let rem = n - i;
    if rem > 0 {
        let mut pad = [0.0f32; 16];
        pad[..rem].copy_from_slice(&dst[i..]);
        // SAFETY: 16-float stack pad; load completes before store.
        unsafe { _mm512_storeu_ps(pad.as_mut_ptr(), eval16!(_mm512_loadu_ps(pad.as_ptr()))) };
        dst[i..].copy_from_slice(&pad[..rem]);
    }
}

/// 16-wide AVX-512F AdaLN row update: `((out[i] - mean) * inv) * (1 + s[i]) + t[i]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn adaln_row_avx512(out: &mut [f32], s: &[f32], t: &[f32], mean: f32, inv: f32) {
    use std::arch::x86_64::*;
    adaln_row_simd!(out, s, t, mean, inv; lanes: 16, unroll: [(r0, 0), (r1, 16)], splat: _mm512_set1_ps, load: _mm512_loadu_ps, store: _mm512_storeu_ps, add: _mm512_add_ps, sub: _mm512_sub_ps, mul: _mm512_mul_ps);
}

/// Dedicated 2×8 AVX2 in-place GELU kernel (`#[inline(never)]`) called from [`group_gelu_plane_avx2`]
/// on 1 KiB L1-resident tiles. Keeping `gelu8` out-of-line inside the same `avx2` target feature avoids
/// `vzeroupper` transitions while giving `gelu8` all 16 YMM registers without spilling against the
/// affine/FiLM broadcast scalars.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn gelu_inplace_avx2(dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let (n, dp, mut i) = (dst.len(), dst.as_mut_ptr(), 0usize);
    // SAFETY: loop bounds ensure `i + 16 <= n` or `i + 8 <= n`.
    unsafe {
        while i + 16 <= n {
            let (r0, r1) = (
                crate::cpu::elementwise::gelu8(_mm256_loadu_ps(dp.add(i))),
                crate::cpu::elementwise::gelu8(_mm256_loadu_ps(dp.add(i + 8))),
            );
            _mm256_storeu_ps(dp.add(i), r0);
            _mm256_storeu_ps(dp.add(i + 8), r1);
            i += 16;
        }
        if i + 8 <= n {
            let r0 = crate::cpu::elementwise::gelu8(_mm256_loadu_ps(dp.add(i)));
            _mm256_storeu_ps(dp.add(i), r0);
            i += 8;
        }
    }
    let rem = n - i;
    if rem > 0 {
        let mut pad = [0.0f32; 8];
        pad[..rem].copy_from_slice(&dst[i..]);
        // SAFETY: 8-float stack pad; load completes before store.
        unsafe {
            _mm256_storeu_ps(pad.as_mut_ptr(), crate::cpu::elementwise::gelu8(_mm256_loadu_ps(pad.as_ptr())))
        };
        dst[i..].copy_from_slice(&pad[..rem]);
    }
}

/// L1-tiled 8-wide AVX2 channel plane update: normalize, apply affine + optional FiLM, and GELU.
///
/// Processes each plane in 256-float (1 KiB) L1-resident tiles so `dst` makes a single outer-cache
/// pass while the affine/FiLM loop and [`gelu_inplace_avx2`] each run with full YMM register headroom.
/// Uses strictly non-FMA arithmetic matching the scalar and AVX-512F paths bit-for-bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn group_gelu_plane_avx2<const HAS_FILM: bool>(
    dst: &mut [f32],
    mean: f32,
    inv: f32,
    gain: f32,
    bias: f32,
    scale: f32,
    shift: f32,
) {
    use std::arch::x86_64::*;
    const L1_TILE: usize = 256;
    let (vm, vi, vg, vb) =
        (_mm256_set1_ps(mean), _mm256_set1_ps(inv), _mm256_set1_ps(gain), _mm256_set1_ps(bias));
    let (vs, vt) = if HAS_FILM {
        (_mm256_set1_ps(scale), _mm256_set1_ps(shift))
    } else {
        (_mm256_setzero_ps(), _mm256_setzero_ps())
    };
    macro_rules! norm8 {
        ($v:expr) => {
            norm_affine_vec!($v, vm, vi, vg, vb, vs, vt, HAS_FILM; add: _mm256_add_ps, sub: _mm256_sub_ps, mul: _mm256_mul_ps)
        };
    }
    for tile in dst.chunks_mut(L1_TILE) {
        let (n, dp, mut i) = (tile.len(), tile.as_mut_ptr(), 0usize);
        // SAFETY: loop bounds ensure `i + 16 <= n` or `i + 8 <= n`.
        unsafe {
            while i + 16 <= n {
                let (z0, z1) = (norm8!(_mm256_loadu_ps(dp.add(i))), norm8!(_mm256_loadu_ps(dp.add(i + 8))));
                _mm256_storeu_ps(dp.add(i), z0);
                _mm256_storeu_ps(dp.add(i + 8), z1);
                i += 16;
            }
            if i + 8 <= n {
                let z0 = norm8!(_mm256_loadu_ps(dp.add(i)));
                _mm256_storeu_ps(dp.add(i), z0);
                i += 8;
            }
        }
        for y in &mut tile[i..] {
            let mut z = ((*y - mean) * inv) * gain + bias;
            if HAS_FILM {
                z = z * scale + shift;
            }
            *y = z;
        }
        // SAFETY: caller verified AVX2; `tile` stays hot in L1D (<= 1 KiB).
        unsafe { gelu_inplace_avx2(tile) };
    }
}

/// Apply single-pass AVX2 GroupNorm + affine + optional FiLM + GELU over all channel planes of a group
/// inside one `target_feature` frame (avoiding per-channel `vzeroupper` transitions).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn group_gelu_group_avx2<const HAS_FILM: bool>(
    out: &mut [f32],
    plane: usize,
    g: &[f32],
    b: &[f32],
    s: &[f32],
    t: &[f32],
    mean: f32,
    inv: f32,
) {
    for (j, dst) in out.chunks_exact_mut(plane).enumerate() {
        let (scale, shift) = if HAS_FILM { (1. + s[j], t[j]) } else { (0.0, 0.0) };
        // SAFETY: caller verified AVX2; parameter slices cover `out.len() / plane` channels.
        unsafe { group_gelu_plane_avx2::<HAS_FILM>(dst, mean, inv, g[j], b[j], scale, shift) };
    }
}

/// 8-wide AVX2 AdaLN row update: `((out[i] - mean) * inv) * (1 + s[i]) + t[i]`.
/// Uses strictly non-FMA arithmetic matching the scalar and AVX-512F paths bit-for-bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn adaln_row_avx2(out: &mut [f32], s: &[f32], t: &[f32], mean: f32, inv: f32) {
    use std::arch::x86_64::*;
    adaln_row_simd!(out, s, t, mean, inv; lanes: 8, unroll: [(r0, 0), (r1, 8), (r2, 16), (r3, 24)], splat: _mm256_set1_ps, load: _mm256_loadu_ps, store: _mm256_storeu_ps, add: _mm256_add_ps, sub: _mm256_sub_ps, mul: _mm256_mul_ps);
}

/// The full-resolution Omni Nano stem has eight groups of four channels.
/// The op has already validated NCHW, the affine shapes and epsilon.
#[cfg(target_arch = "x86_64")]
pub(crate) fn group_silu(
    x: &Tensor,
    groups: usize,
    gamma: &Tensor,
    beta: &Tensor,
    eps: f32,
) -> Result<Option<Tensor>> {
    if groups != 8 || !matches!(x.dims(), [1, 32, _, _]) || crate::is_grad_enabled() {
        return Ok(None);
    }
    let plane = x.numel() / 32;
    if !(4096..=65536).contains(&plane)
        || !plane.is_multiple_of(16)
        || ![x, gamma, beta].into_iter().all(|t| eligible(t) && t.layout().is_contiguous())
        || !crate::cpu::has_avx2()
        || crate::cpu::elementwise::has_avx512f()
    {
        return Ok(None);
    }
    if !(4..=32).contains(&rayon::current_num_threads()) {
        return Ok(None);
    }
    let Some(stamp) = generation(x) else { return Ok(None) };
    let [gain, bias] = snapshots_f32([gamma, beta], "group_norm_film_act")?;
    let d = 4 * plane;
    // A slow worker can hold up a whole group even with just eight workers.
    // Split long updates after the reduction. Tiles never cross channels.
    let tile = if plane.is_multiple_of(CHUNK) { CHUNK } else { plane };
    transform(x, &stamp, d, eps, |row, out, mean, inv| {
        run_par_chunks(out, tile, d >= PAR_MIN, |i, dst| {
            let channel = 4 * row + i * tile / plane;
            // SAFETY: checked AVX2 above.
            unsafe { silu_plane_avx2(dst, mean, inv, gain[channel], bias[channel]) };
        });
    })
}

// Preserve the rounding of LayerNorm, multiply, add and Tensor::silu.
// The convolution epilogue's silu8 uses a different FMA approximation.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn silu_plane_avx2(dst: &mut [f32], mean: f32, inv: f32, gain: f32, bias: f32) {
    use std::arch::x86_64::*;
    let (m, r, g, b) =
        (_mm256_set1_ps(mean), _mm256_set1_ps(inv), _mm256_set1_ps(gain), _mm256_set1_ps(bias));
    let apply = |x| {
        let z = _mm256_mul_ps(_mm256_sub_ps(x, m), r);
        crate::cpu::elementwise::silu_op8(_mm256_add_ps(_mm256_mul_ps(z, g), b))
    };
    let (blocks, tail) = dst.as_chunks_mut::<16>();
    assert!(tail.is_empty());
    for block in blocks {
        let p = block.as_mut_ptr();
        // SAFETY: each block contains two complete, disjoint eight-float vectors.
        unsafe {
            let (lo, hi) = (apply(_mm256_loadu_ps(p)), apply(_mm256_loadu_ps(p.add(8))));
            _mm256_storeu_ps(p, lo);
            _mm256_storeu_ps(p.add(8), hi);
        }
    }
}

/// Affine GroupNorm with either both FiLM arguments or neither, then GELU.
/// Shapes, device agreement and group divisibility have already been checked.
pub(crate) fn group_gelu(
    x: &Tensor,
    groups: usize,
    gamma: &Tensor,
    beta: &Tensor,
    film: Option<(&Tensor, &Tensor)>,
    eps: f32,
) -> Result<Option<Tensor>> {
    if crate::is_grad_enabled()
        || x.numel() < 4096
        || ![x, gamma, beta].into_iter().all(eligible)
        || film.is_some_and(|(a, b)| !eligible(a) || !eligible(b))
    {
        return Ok(None);
    }
    let (n, c, h, w) = x.dims4()?;
    let (plane, channels) = (h * w, c / groups);
    let d = channels * plane;
    // A single huge group is better handled by the ordinary parallel LayerNorm path.
    if n * groups < 2 && d >= PAR_MIN {
        return Ok(None);
    }
    const OP: &str = "group_norm_film_act";
    let Some(stamp) = generation(x) else { return Ok(None) };
    let (g, b, pair) = if let Some((s, t)) = film {
        let [g, b, s, t] = snapshots_f32([gamma, beta, s, t], OP)?;
        (g, b, Some((s, t)))
    } else {
        let [g, b] = snapshots_f32([gamma, beta], OP)?;
        (g, b, None)
    };
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = plane >= 16 && crate::cpu::elementwise::has_avx512f();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512 && plane >= 8 && crate::cpu::has_avx2();
    transform(x, &stamp, d, eps, |row, out, mean, inv| {
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            for (j, dst) in out.chunks_exact_mut(plane).enumerate() {
                let i = row * channels + j;
                let (gain, bias) = (g[i % c], b[i % c]);
                // SAFETY: `use_avx512` checked `has_avx512f()`.
                unsafe {
                    if let Some((s, t)) = &pair {
                        group_gelu_plane_avx512::<true>(dst, mean, inv, gain, bias, 1. + s[i], t[i]);
                    } else {
                        group_gelu_plane_avx512::<false>(dst, mean, inv, gain, bias, 0.0, 0.0);
                    }
                }
            }
            return;
        } else if use_avx2 {
            let base = row * channels;
            let c0 = base % c;
            let (gs, bs) = (&g[c0..c0 + channels], &b[c0..c0 + channels]);
            // SAFETY: `use_avx2` checked `has_avx2()`; `c` is divisible by `groups`, so `c0 + channels <= c`.
            unsafe {
                if let Some((s, t)) = &pair {
                    group_gelu_group_avx2::<true>(
                        out,
                        plane,
                        gs,
                        bs,
                        &s[base..base + channels],
                        &t[base..base + channels],
                        mean,
                        inv,
                    );
                } else {
                    group_gelu_group_avx2::<false>(out, plane, gs, bs, &[], &[], mean, inv);
                }
            }
            return;
        }
        for (j, dst) in out.chunks_exact_mut(plane).enumerate() {
            let i = row * channels + j;
            let (gain, bias) = (g[i % c], b[i % c]);
            if let Some((s, t)) = &pair {
                let (scale, shift) = (1. + s[i], t[i]);
                for y in dst {
                    *y = (((*y - mean) * inv) * gain + bias) * scale + shift;
                }
            } else {
                for y in dst {
                    *y = ((*y - mean) * inv) * gain + bias;
                }
            }
        }
        // Adding -0 preserves the sign of zero in the ordinary GELU.
        bias_act_inplace(Some(UnaryOp::Gelu), -0., out);
    })
}

/// Non-affine LayerNorm followed by both AdaLN projections. Each token
/// broadcasts the two coefficients at its own batch and feature index.
pub(crate) fn adaln(x: &Tensor, scale: &Tensor, shift: &Tensor, eps: f32) -> Result<Option<Tensor>> {
    if crate::is_grad_enabled() || x.numel() < 4096 || ![x, scale, shift].into_iter().all(eligible) {
        return Ok(None);
    }
    let d = x.dims()[x.rank() - 1];
    let tokens = x.numel() / d / x.dims()[0];
    if tokens == 1 {
        return Ok(None);
    }
    let Some(stamp) = generation(x) else { return Ok(None) };
    let [scale, shift] = snapshots_f32([scale, shift], "layer_norm_adaln")?;
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = d >= 16 && crate::cpu::elementwise::has_avx512f();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512 && d >= 8 && crate::cpu::has_avx2();
    transform(x, &stamp, d, eps, |row, out, mean, inv| {
        let start = row / tokens * d;
        let s = &scale[start..start + d];
        let t = &shift[start..start + d];
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            // SAFETY: `use_avx512` checked `has_avx512f()`.
            unsafe { adaln_row_avx512(out, s, t, mean, inv) };
            return;
        } else if use_avx2 {
            // SAFETY: `use_avx2` checked `has_avx2()`.
            unsafe { adaln_row_avx2(out, s, t, mean, inv) };
            return;
        }
        for i in 0..d {
            out[i] = ((out[i] - mean) * inv) * (1. + s[i]) + t[i];
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::test_support::{assert_tensor_bits_eq, assert_tensor_same, with_threads_no_grad};
    use crate::{NormAct, no_grad, rng::Rng};

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn group_silu_matches_unary_rounding_and_channel_order() -> Result<()> {
        if !crate::cpu::has_avx2() || crate::cpu::elementwise::has_avx512f() {
            return Ok(());
        }
        let mut rng = Rng::seed(4901);
        let params = Tensor::randn([65], 0., 0.7, &mut rng);
        let (g, b) = (params.narrow(0, 1, 32)?, params.narrow(0, 33, 32)?);
        // An offset view, a non-CHUNK plane, and multiple pieces per channel.
        for (threads, h, w) in [(4, 64, 64), (4, 96, 96), (8, 128, 128)] {
            let x = Tensor::randn([2, 32, h, w], 0., 1., &mut rng).narrow(0, 1, 1)?;
            with_threads_no_grad(threads, || -> Result<()> {
                let want = x.group_norm(8, Some(&g), Some(&b), 1e-5)?.silu()?;
                let got = group_silu(&x, 8, &g, &b, 1e-5)?.expect("eligible");
                assert_tensor_bits_eq(&got, &want, "GroupNorm + unary SiLU");
                let auto = x.group_norm_act(8, Some(&g), Some(&b), 1e-5, NormAct::Silu)?;
                assert_tensor_bits_eq(&auto, &want, "dispatch");
                Ok(())
            })?;
        }
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn group_silu_preserves_gradients_and_declines_other_layouts() -> Result<()> {
        let mut rng = Rng::seed(4902);
        let x = Tensor::randn([1, 32, 64, 64], 0., 1., &mut rng).requires_grad_();
        let g = Tensor::randn([32], 1., 0.2, &mut rng).requires_grad_();
        let b = Tensor::randn([32], 0., 0.2, &mut rng).requires_grad_();
        let direct = |input: &Tensor| group_silu(input, 8, &g, &b, 1e-5);
        crate::cpu::test_support::with_threads(4, || -> Result<()> {
            assert!(direct(&x)?.is_none());
            let y = x.group_norm_act(8, Some(&g), Some(&b), 1e-5, NormAct::Silu)?;
            let want = x.group_norm(8, Some(&g), Some(&b), 1e-5)?.silu()?;
            let (got, expected) = (y.sum_all()?.backward()?, want.sum_all()?.backward()?);
            for input in [&x, &g, &b] {
                assert_tensor_bits_eq(got.get(input).unwrap(), expected.get(input).unwrap(), "gradient");
            }
            let _ng = no_grad();
            assert!(direct(&x.transpose(2, 3)?)?.is_none());
            assert!(direct(&x.narrow(2, 0, 32)?.contiguous()?)?.is_none());
            assert!(direct(&Tensor::zeros([1, 32, 65, 65]))?.is_none());
            assert!(direct(&x.to_dtype(DType::F16)?)?.is_none());
            assert!(group_silu(&x, 4, &g, &b, 1e-5)?.is_none());
            let scale = Tensor::full([1, 32], -0.5);
            let film =
                x.group_norm_film_act(8, Some(&g), Some(&b), Some(&scale), None, 1e-5, NormAct::Silu)?;
            let reference = x.group_norm(8, Some(&g), Some(&b), 1e-5)?.mul_scalar(0.5)?.silu()?;
            assert_tensor_bits_eq(&film, &reference, "partial FiLM");
            Ok(())
        })?;
        with_threads_no_grad(1, || assert!(direct(&x).unwrap().is_none()));
        Ok(())
    }

    fn assert_edge_bits(vals: &[f32], tag: &str) {
        assert!(vals.iter().any(|v| v.to_bits() == (-0.0f32).to_bits()), "{tag}: missing -0.0");
        assert!(vals.iter().any(|v| v.to_bits() == 0.0f32.to_bits()), "{tag}: missing +0.0");
        assert!(vals.iter().any(|v| v.is_infinite()), "{tag}: missing inf");
        assert!(vals.iter().any(|v| v.is_nan()), "{tag}: missing NaN");
    }

    #[test]
    fn conditioned_group_gelu_and_adaln_parity_tails_and_locking() -> Result<()> {
        let mut rng = Rng::seed(82035);
        // 1. Strided GroupNorm+FiLM+GELU & dtype/empty declines.
        let x = Tensor::randn([3, 16, 15, 19], 0., 0.8, &mut rng).transpose(2, 3)?;
        let (g, b, pair) = (
            Tensor::randn([16], 1., 0.3, &mut rng),
            Tensor::randn([16], 0., 0.3, &mut rng),
            Tensor::randn([3, 32], 0., 0.3, &mut rng),
        );
        let (a, t) = (pair.narrow(1, 0, 16)?, pair.narrow(1, 16, 16)?);
        let run_gn = |film: bool| {
            x.group_norm_film_act(
                4,
                Some(&g),
                Some(&b),
                film.then_some(&a),
                film.then_some(&t),
                1e-4,
                NormAct::Gelu,
            )
        };
        assert!(group_gelu(&x, 4, &g, &b, None, 1e-4)?.is_none());
        for film in [false, true] {
            let want = run_gn(film)?;
            let _ng = no_grad();
            assert_tensor_bits_eq(
                &group_gelu(&x, 4, &g, &b, film.then_some((&a, &t)), 1e-4)?.unwrap(),
                &want,
                "direct",
            );
            assert_tensor_bits_eq(&run_gn(film)?, &want, "auto");
        }
        crate::with_no_grad(|| -> Result<()> {
            assert!(group_gelu(&x.to_dtype(DType::F16)?, 4, &g, &b, None, 1e-4)?.is_none());
            assert!(group_gelu(&x.narrow(0, 0, 0)?, 4, &g, &b, None, 1e-4)?.is_none());
            Ok(())
        })?;

        // 2. AdaLN shared views + tail tokens across 1 and 4 threads.
        let (xa, pa) = (
            Tensor::randn([3, 131, 128], 0., 1., &mut Rng::seed(104)).narrow(2, 1, 127)?,
            Tensor::randn([3, 1, 6 * 127], 0., 0.3, &mut Rng::seed(105)),
        );
        let (sc, sh) = (pa.narrow(2, 127, 127)?, pa.narrow(2, 0, 127)?);
        let run_ad = || xa.layer_norm_adaln(None, None, Some(&sc), Some(&sh), 1e-5);
        let exp_ad = run_ad()?;
        assert!(adaln(&xa, &sc, &sh, 1e-5)?.is_none());
        for threads in [1, 4] {
            with_threads_no_grad(threads, || -> Result<()> {
                assert_tensor_bits_eq(&adaln(&xa, &sc, &sh, 1e-5)?.unwrap(), &exp_ad, "adaln");
                assert_tensor_bits_eq(&run_ad()?, &exp_ad, "adaln auto");
                Ok(())
            })?;
        }

        // 3. Stale/locked tiles & contiguous offset rejection.
        let inp = Tensor::randn([3, 129, 256], 0., 1., &mut Rng::seed(153));
        let xo = inp.narrow(0, 1, 2)?;
        let (so, to) = (xo.narrow(1, 0, 1)?, xo.narrow(1, 128, 1)?);
        let exp_o = xo.layer_norm_adaln(None, None, Some(&so), Some(&to), 1e-5)?;
        crate::with_no_grad(|| -> Result<()> {
            assert_tensor_bits_eq(&adaln(&xo, &so, &to, 1e-5)?.unwrap(), &exp_o, "offset");
            let (stamp, v0) = (generation(&xo).unwrap(), xo.storage_version());
            {
                let _w = inp.cell().write_unversioned();
                assert!(generation(&xo).is_none() && copy_tile(&xo, inp.numel() / 3, &mut [0.]).is_none());
            }
            assert!(
                xo.storage_version() == v0 && transform(&xo, &stamp, 256, 1e-5, |_, _, _, _| {})?.is_none()
            );
            let cur = generation(&xo).unwrap();
            assert!(
                transform(&xo, &cur, 256, 1e-5, |row, _, _, _| {
                    if row == 0 {
                        inp.cell().write().as_cpu_mut("t").unwrap().as_f32_mut("t").unwrap()
                            [inp.numel() / 3] = 0.;
                    }
                })?
                .is_none()
            );
            Ok(())
        })?;

        // 4. Odd channel/width tails + f64 stat fallback (1e20) across threads.
        let mut r2 = Rng::seed(610);
        let xbig = Tensor::randn([2, 15, 31, 41], 0., 1., &mut r2).mul_scalar(1e20)?;
        let (gb, bb, sb, tb) = (
            Tensor::randn([15], 1., 0.05, &mut r2),
            Tensor::randn([15], 0., 0.1, &mut r2),
            Tensor::randn([2, 15, 1, 1], 0., 0.1, &mut r2),
            Tensor::randn([2, 15], 0., 0.1, &mut r2),
        );
        let run_b =
            |shift| xbig.group_norm_film_act(5, Some(&gb), Some(&bb), Some(&sb), shift, 1e-5, NormAct::Gelu);
        let (w1, w0) = (run_b(Some(&tb))?, run_b(None)?);
        for threads in [1, 4] {
            with_threads_no_grad(threads, || -> Result<()> {
                assert_tensor_bits_eq(&run_b(Some(&tb))?, &w1, "shift");
                assert_tensor_bits_eq(&run_b(None)?, &w0, "no shift");
                Ok(())
            })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn check_gn_film(
        x: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        s: &Tensor,
        t: &Tensor,
        eps: f32,
        same_nan: bool,
        tag: &str,
    ) -> Result<()> {
        for film in [false, true] {
            let want = x.group_norm_film_act(
                4,
                Some(g),
                Some(beta),
                film.then_some(s),
                film.then_some(t),
                eps,
                NormAct::Gelu,
            )?;
            let got =
                crate::with_no_grad(|| group_gelu(x, 4, g, beta, film.then_some((s, t)), eps))?.unwrap();
            let lbl = format!("{tag} film={film}");
            if same_nan {
                assert_tensor_same(&got, &want, &lbl);
                assert_edge_bits(&got.to_vec::<f32>()?, &lbl);
            } else {
                assert_tensor_bits_eq(&got, &want, &lbl);
            }
        }
        Ok(())
    }

    #[test]
    fn avx2_widths_and_signed_zeros_nonfinite_match_composite() -> Result<()> {
        let mut rng = Rng::seed(202_602);
        for &w in &[8usize, 15, 16, 23, 31, 32, 64, 128, 256] {
            let b = 4096usize.div_ceil(16 * w).max(2);
            let x = Tensor::randn([b, 16, 1, w], 0.0, 1.3, &mut rng);
            let (g, beta, pair) = (
                Tensor::randn([16], 1.0, 0.25, &mut rng),
                Tensor::randn([16], 0.0, 0.25, &mut rng),
                Tensor::randn([b, 32], 0.0, 0.25, &mut rng),
            );
            check_gn_film(
                &x,
                &g,
                &beta,
                &pair.narrow(1, 0, 16)?,
                &pair.narrow(1, 16, 16)?,
                1e-5,
                false,
                &format!("group_gelu plane={w}"),
            )?;
            let tokens = 4096usize.div_ceil(2 * w).max(2);
            let (xa, pa) = (
                Tensor::randn([2, tokens, w], 0.0, 1.3, &mut rng),
                Tensor::randn([2, 1, 6 * w], 0.0, 0.3, &mut rng),
            );
            let (sc, sh) = (pa.narrow(2, w, w)?, pa.narrow(2, 0, w)?);
            let want = xa.layer_norm_adaln(None, None, Some(&sc), Some(&sh), 1e-5)?;
            let got = crate::with_no_grad(|| adaln(&xa, &sc, &sh, 1e-5))?.unwrap();
            assert_tensor_bits_eq(&got, &want, &format!("adaln d={w}"));
        }

        // Signed zeros & non-finite propagation for GroupNorm+FiLM+GELU and AdaLN.
        let seed_edge_row = |dst: &mut [f32], nonfinite: bool| {
            let n = dst.len();
            dst[..4].copy_from_slice(&[1.0, -1.0, 0.0, -0.0]);
            dst[n - 1] = -0.0;
            if nonfinite {
                dst[4..8].copy_from_slice(&[
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NAN,
                    f32::from_bits(0x7fc0_1234),
                ]);
            }
        };
        let (b, c, plane) = (2usize, 16, 131);
        let mut xd = vec![0.0f32; b * c * plane];
        for i in 0..b * c {
            seed_edge_row(&mut xd[i * plane..(i + 1) * plane], i / c == 1 && i % c >= 12);
        }
        let x = Tensor::from_vec(xd, [b, c, 1, plane])?;
        let (mut gd, mut bd) = (vec![1.0f32; c], vec![0.0f32; c]);
        for ch in (1..c).step_by(2) {
            (gd[ch], bd[ch]) = (-1.0, -0.0);
        }
        (bd[6], bd[8]) = (f32::INFINITY, f32::NEG_INFINITY);
        check_gn_film(
            &x,
            &Tensor::from_vec(gd, [c])?,
            &Tensor::from_vec(bd, [c])?,
            &Tensor::zeros([b, c]),
            &Tensor::full([b, c], -0.0),
            1e-5,
            true,
            "group_gelu edge",
        )?;

        let (ab, tokens, d) = (2usize, 70, 31);
        let mut ax = vec![0.0f32; ab * tokens * d];
        for r in 0..ab * tokens {
            seed_edge_row(&mut ax[r * d..(r + 1) * d], r + 1 == ab * tokens);
        }
        let (mut s_ln, mut t_ln) = (vec![0.0f32; ab * d], vec![-0.0f32; ab * d]);
        (1..ab * d).step_by(2).for_each(|i| s_ln[i] = -2.0);
        (t_ln[0], t_ln[4], t_ln[5]) = (0.0, f32::INFINITY, f32::NEG_INFINITY);
        let (x_ln, scale, shift) = (
            Tensor::from_vec(ax, [ab, tokens, d])?,
            Tensor::from_vec(s_ln, [ab, 1, d])?,
            Tensor::from_vec(t_ln, [ab, 1, d])?,
        );
        let want_ln = x_ln.layer_norm_adaln(None, None, Some(&scale), Some(&shift), 1e-5)?;
        let got_ln = crate::with_no_grad(|| adaln(&x_ln, &scale, &shift, 1e-5))?.unwrap();
        assert_tensor_same(&got_ln, &want_ln, "adaln edge");
        assert_edge_bits(&got_ln.to_vec::<f32>()?, "adaln");
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_direct_kernels_match_scalar_bit_exact_on_extremes_and_tails() {
        use crate::cpu::test_support::assert_same_slice;
        if !crate::cpu::has_avx2() {
            return;
        }
        #[rustfmt::skip]
        const SPECIALS: &[f32] = &[
            -100.0, -20.0, -10.0, -1.5, -0.625, -1e-6, -f32::MIN_POSITIVE, -f32::from_bits(1),
            -0.0, 0.0, f32::from_bits(1), f32::MIN_POSITIVE, 1e-6, 0.625, 1.5, 10.0, 20.0, 100.0,
            f32::MAX, f32::MIN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::from_bits(0x7fc0_1234),
        ];
        for &len in &[1usize, 7, 8, 9, 15, 16, 17, 23, 31, 32, 64, 255, 256, 263] {
            let input: Vec<f32> = (0..len).map(|i| SPECIALS[i % SPECIALS.len()]).collect();
            for &(m, inv, g, b, sc, sh) in &[
                (0.0f32, 1.0, -1.0, -0.0, 1.0, -0.0),
                (-0.0, 1.0, 1.0, -0.0, -1.0, -0.0),
                (0.37, 1.42, 0.85, -0.19, 1.13, 0.27),
                (0.0, f32::INFINITY, 1.0, 0.0, 1.0, 0.0),
                (f32::NAN, 1.0, 1.0, 0.0, 1.0, 0.0),
            ] {
                for film in [false, true] {
                    let (mut got, mut want) = (input.clone(), input.clone());
                    for y in &mut want {
                        let z = ((*y - m) * inv) * g + b;
                        *y = if film { z * sc + sh } else { z };
                    }
                    bias_act_inplace(Some(UnaryOp::Gelu), -0.0, &mut want);
                    // SAFETY: `has_avx2()` checked above.
                    unsafe {
                        if film {
                            group_gelu_plane_avx2::<true>(&mut got, m, inv, g, b, sc, sh);
                        } else {
                            group_gelu_plane_avx2::<false>(&mut got, m, inv, g, b, 0.0, 0.0);
                        }
                    }
                    assert_same_slice(&got, &want, &format!("plane_avx2 len={len} film={film}"));
                }
            }
            let s: Vec<f32> = (0..len).map(|i| SPECIALS[(i * 3 + 5) % SPECIALS.len()]).collect();
            let t: Vec<f32> = (0..len).map(|i| SPECIALS[(i * 5 + 11) % SPECIALS.len()]).collect();
            for &(m, inv) in &[(0.0f32, 1.0), (-0.0, 1.0), (-0.25, 1.75), (f32::NAN, 1.0)] {
                let (mut got, mut want) = (input.clone(), input.clone());
                for k in 0..len {
                    want[k] = ((want[k] - m) * inv) * (1.0 + s[k]) + t[k];
                }
                // SAFETY: `has_avx2()` checked above.
                unsafe { adaln_row_avx2(&mut got, &s, &t, m, inv) };
                assert_same_slice(&got, &want, &format!("adaln_avx2 len={len}"));
            }
        }
    }
}
