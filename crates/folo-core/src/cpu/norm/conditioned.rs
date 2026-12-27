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
        ($v:expr) => {{
            let mut z = _mm512_mul_ps(_mm512_sub_ps($v, vm), vi);
            z = _mm512_add_ps(_mm512_mul_ps(z, vg), vb);
            if HAS_FILM {
                z = _mm512_add_ps(_mm512_mul_ps(z, vs), vt);
            }
            crate::cpu::elementwise::gelu16(z)
        }};
    }
    let (n, dp, mut i) = (dst.len(), dst.as_mut_ptr(), 0usize);
    // SAFETY: loop bounds ensure `i + 32 <= n` or `i + 16 <= n`.
    unsafe {
        while i + 32 <= n {
            let r0 = eval16!(_mm512_loadu_ps(dp.add(i)));
            let r1 = eval16!(_mm512_loadu_ps(dp.add(i + 16)));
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
        unsafe {
            let r = eval16!(_mm512_loadu_ps(pad.as_ptr()));
            _mm512_storeu_ps(pad.as_mut_ptr(), r);
        }
        dst[i..].copy_from_slice(&pad[..rem]);
    }
}

/// 16-wide AVX-512F AdaLN row update: `((out[i] - mean) * inv) * (1 + s[i]) + t[i]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn adaln_row_avx512(out: &mut [f32], s: &[f32], t: &[f32], mean: f32, inv: f32) {
    use std::arch::x86_64::*;
    let n = out.len();
    assert!(s.len() == n && t.len() == n);
    let (vm, vi, one) = (_mm512_set1_ps(mean), _mm512_set1_ps(inv), _mm512_set1_ps(1.0));
    let (dp, sp, tp) = (out.as_mut_ptr(), s.as_ptr(), t.as_ptr());
    macro_rules! eval16 {
        ($off:expr) => {{
            let x = _mm512_loadu_ps(dp.add($off));
            let sv = _mm512_add_ps(one, _mm512_loadu_ps(sp.add($off)));
            let tv = _mm512_loadu_ps(tp.add($off));
            _mm512_add_ps(_mm512_mul_ps(_mm512_mul_ps(_mm512_sub_ps(x, vm), vi), sv), tv)
        }};
    }
    let mut i = 0usize;
    // SAFETY: lengths asserted equal above; loop checks `i + 32 <= n` and `i + 16 <= n`.
    unsafe {
        while i + 32 <= n {
            let r0 = eval16!(i);
            let r1 = eval16!(i + 16);
            _mm512_storeu_ps(dp.add(i), r0);
            _mm512_storeu_ps(dp.add(i + 16), r1);
            i += 32;
        }
        if i + 16 <= n {
            let r0 = eval16!(i);
            _mm512_storeu_ps(dp.add(i), r0);
            i += 16;
        }
    }
    for k in i..n {
        out[k] = ((out[k] - mean) * inv) * (1. + s[k]) + t[k];
    }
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
            let r0 = crate::cpu::elementwise::gelu8(_mm256_loadu_ps(dp.add(i)));
            let r1 = crate::cpu::elementwise::gelu8(_mm256_loadu_ps(dp.add(i + 8)));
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
            let r = crate::cpu::elementwise::gelu8(_mm256_loadu_ps(pad.as_ptr()));
            _mm256_storeu_ps(pad.as_mut_ptr(), r);
        }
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
        ($v:expr) => {{
            let mut z = _mm256_mul_ps(_mm256_sub_ps($v, vm), vi);
            z = _mm256_add_ps(_mm256_mul_ps(z, vg), vb);
            if HAS_FILM {
                z = _mm256_add_ps(_mm256_mul_ps(z, vs), vt);
            }
            z
        }};
    }
    for tile in dst.chunks_mut(L1_TILE) {
        let (n, dp, mut i) = (tile.len(), tile.as_mut_ptr(), 0usize);
        // SAFETY: loop bounds ensure `i + 16 <= n` or `i + 8 <= n`.
        unsafe {
            while i + 16 <= n {
                let z0 = norm8!(_mm256_loadu_ps(dp.add(i)));
                let z1 = norm8!(_mm256_loadu_ps(dp.add(i + 8)));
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
    let n = out.len();
    assert!(s.len() == n && t.len() == n);
    let (vm, vi, one) = (_mm256_set1_ps(mean), _mm256_set1_ps(inv), _mm256_set1_ps(1.0));
    let (dp, sp, tp) = (out.as_mut_ptr(), s.as_ptr(), t.as_ptr());
    macro_rules! eval8 {
        ($off:expr) => {{
            let x = _mm256_loadu_ps(dp.add($off));
            let sv = _mm256_add_ps(one, _mm256_loadu_ps(sp.add($off)));
            let tv = _mm256_loadu_ps(tp.add($off));
            _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(x, vm), vi), sv), tv)
        }};
    }
    let mut i = 0usize;
    // SAFETY: lengths asserted equal above; loops check `i + 32 <= n` and `i + 8 <= n`.
    unsafe {
        while i + 32 <= n {
            let r0 = eval8!(i);
            let r1 = eval8!(i + 8);
            let r2 = eval8!(i + 16);
            let r3 = eval8!(i + 24);
            _mm256_storeu_ps(dp.add(i), r0);
            _mm256_storeu_ps(dp.add(i + 8), r1);
            _mm256_storeu_ps(dp.add(i + 16), r2);
            _mm256_storeu_ps(dp.add(i + 24), r3);
            i += 32;
        }
        while i + 8 <= n {
            let r0 = eval8!(i);
            _mm256_storeu_ps(dp.add(i), r0);
            i += 8;
        }
    }
    for k in i..n {
        out[k] = ((out[k] - mean) * inv) * (1. + s[k]) + t[k];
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
    use crate::cpu::test_support::{assert_tensor_bits_eq, with_threads_no_grad};
    use crate::{NormAct, no_grad, rng::Rng};

    #[test]
    fn affine_group_normalization_uses_each_samples_strided_modulation() -> Result<()> {
        let mut rng = Rng::seed(82035);
        let x = Tensor::randn([3, 16, 15, 19], 0., 0.8, &mut rng).transpose(2, 3)?;
        let (g, b, pair) = (
            Tensor::randn([16], 1., 0.3, &mut rng),
            Tensor::randn([16], 0., 0.3, &mut rng),
            Tensor::randn([3, 32], 0., 0.3, &mut rng),
        );
        let (a, t) = (pair.narrow(1, 0, 16)?, pair.narrow(1, 16, 16)?);
        let run = |film: bool| {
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
            let reference = run(film)?;
            let _guard = no_grad();
            assert_tensor_bits_eq(
                &group_gelu(&x, 4, &g, &b, film.then_some((&a, &t)), 1e-4)?.unwrap(),
                &reference,
                "direct",
            );
            assert_tensor_bits_eq(&run(film)?, &reference, "auto");
        }
        let _guard = no_grad();
        assert!(group_gelu(&x.to_dtype(DType::F16)?, 4, &g, &b, None, 1e-4)?.is_none());
        assert!(group_gelu(&x.narrow(0, 0, 0)?, 4, &g, &b, None, 1e-4)?.is_none());
        Ok(())
    }

    #[test]
    fn adaptive_layer_norm_matches_composite_with_shared_views_and_tail_tokens() -> Result<()> {
        let mut rng = Rng::seed(104);
        let x = Tensor::randn([3, 131, 128], 0., 1., &mut rng).narrow(2, 1, 127)?;
        let pair = Tensor::randn([3, 1, 6 * 127], 0., 0.3, &mut rng);
        let (scale, shift) = (pair.narrow(2, 127, 127)?, pair.narrow(2, 0, 127)?);
        let run = || x.layer_norm_adaln(None, None, Some(&scale), Some(&shift), 1e-5);
        let expected = run()?;
        assert!(adaln(&x, &scale, &shift, 1e-5)?.is_none());
        for threads in [1, 4] {
            with_threads_no_grad(threads, || -> Result<()> {
                assert_tensor_bits_eq(&adaln(&x, &scale, &shift, 1e-5)?.unwrap(), &expected, "adaln");
                assert_tensor_bits_eq(&run()?, &expected, "adaln auto");
                Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn reject_stale_or_locked_tiles_and_handle_contiguous_offsets() -> Result<()> {
        let mut rng = Rng::seed(153);
        let input = Tensor::randn([3, 129, 256], 0., 1., &mut rng);
        let x = input.narrow(0, 1, 2)?;
        let (scale, shift) = (x.narrow(1, 0, 1)?, x.narrow(1, 128, 1)?);
        let expected = x.layer_norm_adaln(None, None, Some(&scale), Some(&shift), 1e-5)?;
        let _guard = no_grad();
        assert_tensor_bits_eq(&adaln(&x, &scale, &shift, 1e-5)?.unwrap(), &expected, "offset");

        let (stamp, old_version) = (generation(&x).unwrap(), x.storage_version());
        {
            let _write = input.cell().write_unversioned();
            assert!(generation(&x).is_none() && copy_tile(&x, input.numel() / 3, &mut [0.]).is_none());
        }
        assert_eq!(x.storage_version(), old_version);
        assert!(transform(&x, &stamp, 256, 1e-5, |_, _, _, _| {})?.is_none());
        let current = generation(&x).unwrap();
        assert!(
            transform(&x, &current, 256, 1e-5, |row, _, _, _| {
                // Mutate through another view between the read and the final
                // check. No tile guard is live while its own apply callback runs.
                if row == 0 {
                    let mut data = input.cell().write();
                    data.as_cpu_mut("test").unwrap().as_f32_mut("test").unwrap()[input.numel() / 3] = 0.;
                }
            })?
            .is_none()
        );
        Ok(())
    }

    #[test]
    fn group_tails_preserve_rounding_and_f64_stat_fallback() -> Result<()> {
        // Odd channel counts and widths leave partial SIMD lanes and change
        // the group boundary between independent batches.
        let mut rng = Rng::seed(610);
        let x = Tensor::randn([2, 15, 31, 41], 0., 1., &mut rng).mul_scalar(1e20)?;
        let (g, b, s, t) = (
            Tensor::randn([15], 1., 0.05, &mut rng),
            Tensor::randn([15], 0., 0.1, &mut rng),
            Tensor::randn([2, 15, 1, 1], 0., 0.1, &mut rng),
            Tensor::randn([2, 15], 0., 0.1, &mut rng),
        );
        let run = |shift| x.group_norm_film_act(5, Some(&g), Some(&b), Some(&s), shift, 1e-5, NormAct::Gelu);
        let (want, one) = (run(Some(&t))?, run(None)?);
        for threads in [1, 4] {
            with_threads_no_grad(threads, || -> Result<()> {
                assert_tensor_bits_eq(&run(Some(&t))?, &want, "shift");
                assert_tensor_bits_eq(&run(None)?, &one, "no shift");
                Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn avx2_widths_for_group_gelu_and_adaln_match_composite_bit_exact() -> Result<()> {
        let mut rng = Rng::seed(202_602);
        const WIDTHS: &[usize] = &[8, 15, 16, 23, 31, 32, 64, 128, 256];

        for &plane in WIDTHS {
            let (c, groups) = (16usize, 4usize);
            let b = 4096usize.div_ceil(c * plane).max(2);
            let x = Tensor::randn([b, c, 1, plane], 0.0, 1.3, &mut rng);
            let g = Tensor::randn([c], 1.0, 0.25, &mut rng);
            let beta = Tensor::randn([c], 0.0, 0.25, &mut rng);
            let pair = Tensor::randn([b, 2 * c], 0.0, 0.25, &mut rng);
            let (s, t) = (pair.narrow(1, 0, c)?, pair.narrow(1, c, c)?);
            for film in [false, true] {
                let want = x.group_norm_film_act(
                    groups,
                    Some(&g),
                    Some(&beta),
                    film.then_some(&s),
                    film.then_some(&t),
                    1e-5,
                    NormAct::Gelu,
                )?;
                let _ng = no_grad();
                let got = group_gelu(&x, groups, &g, &beta, film.then_some((&s, &t)), 1e-5)?.unwrap();
                assert_tensor_bits_eq(&got, &want, &format!("group_gelu plane={plane} film={film}"));
            }
        }

        for &d in WIDTHS {
            let b = 2usize;
            let tokens = 4096usize.div_ceil(b * d).max(2);
            let x = Tensor::randn([b, tokens, d], 0.0, 1.3, &mut rng);
            let pair = Tensor::randn([b, 1, 6 * d], 0.0, 0.3, &mut rng);
            let (scale, shift) = (pair.narrow(2, d, d)?, pair.narrow(2, 0, d)?);
            let want = x.layer_norm_adaln(None, None, Some(&scale), Some(&shift), 1e-5)?;
            let _ng = no_grad();
            let got = adaln(&x, &scale, &shift, 1e-5)?.unwrap();
            assert_tensor_bits_eq(&got, &want, &format!("adaln d={d}"));
        }
        Ok(())
    }

    #[test]
    fn conditioned_signed_zeros_and_nonfinite_match_composite_bit_exact() -> Result<()> {
        use crate::cpu::test_support::assert_tensor_same;

        // Construct a group whose mean is exactly +0.0 and whose plane contains both +0.0 and -0.0
        // after affine + FiLM so signed-zero preservation in GELU and AdaLN is exercised end-to-end.
        let (b, c, groups, h, w) = (2usize, 16, 4, 1, 131);
        let plane = h * w;
        let mut x_data = vec![0.0f32; b * c * plane];
        for batch in 0..b {
            for ch in 0..c {
                let base = (batch * c + ch) * plane;
                x_data[base] = 1.0;
                x_data[base + 1] = -1.0;
                x_data[base + 2] = 0.0;
                x_data[base + 3] = -0.0;
                x_data[base + plane - 1] = -0.0;
                // Inject non-finite values in batch 1, group 3 (channels 12..16).
                if batch == 1 && ch >= 12 {
                    x_data[base + 4] = f32::INFINITY;
                    x_data[base + 5] = f32::NEG_INFINITY;
                    x_data[base + 6] = f32::NAN;
                    x_data[base + 7] = f32::from_bits(0x7fc0_1234);
                }
            }
        }
        let x = Tensor::from_vec(x_data, [b, c, h, w])?;
        let mut g_data = vec![1.0f32; c];
        let mut b_data = vec![0.0f32; c];
        // Odd channels negate normalized 0.0 -> -0.0 and add -0.0 so -0.0 reaches GELU directly;
        // channels 6 and 8 inject +/-inf through beta so non-finite GELU saturation is exercised too.
        for ch in (1..c).step_by(2) {
            g_data[ch] = -1.0;
            b_data[ch] = -0.0;
        }
        b_data[6] = f32::INFINITY;
        b_data[8] = f32::NEG_INFINITY;
        let g = Tensor::from_vec(g_data, [c])?;
        let beta = Tensor::from_vec(b_data, [c])?;
        let s = Tensor::from_vec(vec![0.0f32; b * c], [b, c])?;
        let t = Tensor::from_vec(vec![-0.0f32; b * c], [b, c])?;

        for film in [false, true] {
            let want = x.group_norm_film_act(
                groups,
                Some(&g),
                Some(&beta),
                film.then_some(&s),
                film.then_some(&t),
                1e-5,
                NormAct::Gelu,
            )?;
            let _ng = no_grad();
            let got = group_gelu(&x, groups, &g, &beta, film.then_some((&s, &t)), 1e-5)?.unwrap();
            assert_tensor_same(&got, &want, &format!("group_gelu edge film={film}"));
            let vals = got.to_vec::<f32>()?;
            assert!(
                vals.iter().any(|v| v.to_bits() == (-0.0f32).to_bits()),
                "expected -0.0 output bit pattern for film={film}"
            );
            assert!(
                vals.iter().any(|v| v.to_bits() == 0.0f32.to_bits()),
                "expected +0.0 output bit pattern for film={film}"
            );
            assert!(vals.iter().any(|v| v.is_infinite()), "expected inf output for film={film}");
            assert!(vals.iter().any(|v| v.is_nan()), "expected NaN output for film={film}");
        }

        // AdaLN with signed zeros, s = -2.0 (1 + s = -1.0), and non-finite entries on odd d = 31.
        let (ab, tokens, d) = (2usize, 70, 31);
        let mut ax = vec![0.0f32; ab * tokens * d];
        for r in 0..ab * tokens {
            let base = r * d;
            ax[base] = 1.0;
            ax[base + 1] = -1.0;
            ax[base + 2] = 0.0;
            ax[base + 3] = -0.0;
            ax[base + d - 1] = -0.0;
            if r == ab * tokens - 1 {
                ax[base + 4] = f32::INFINITY;
                ax[base + 5] = f32::NEG_INFINITY;
                ax[base + 6] = f32::NAN;
                ax[base + 7] = f32::from_bits(0x7fc0_5678);
            }
        }
        let x_ln = Tensor::from_vec(ax, [ab, tokens, d])?;
        let mut s_ln = vec![0.0f32; ab * d];
        let mut t_ln = vec![-0.0f32; ab * d];
        for i in (1..ab * d).step_by(2) {
            s_ln[i] = -2.0;
        }
        t_ln[0] = 0.0;
        t_ln[4] = f32::INFINITY;
        t_ln[5] = f32::NEG_INFINITY;
        let scale = Tensor::from_vec(s_ln, [ab, 1, d])?;
        let shift = Tensor::from_vec(t_ln, [ab, 1, d])?;
        let want_ln = x_ln.layer_norm_adaln(None, None, Some(&scale), Some(&shift), 1e-5)?;
        let _ng = no_grad();
        let got_ln = adaln(&x_ln, &scale, &shift, 1e-5)?.unwrap();
        assert_tensor_same(&got_ln, &want_ln, "adaln edge");
        let ln_vals = got_ln.to_vec::<f32>()?;
        assert!(ln_vals.iter().any(|v| v.to_bits() == (-0.0f32).to_bits()), "expected -0.0 in adaln");
        assert!(ln_vals.iter().any(|v| v.to_bits() == 0.0f32.to_bits()), "expected +0.0 in adaln");
        assert!(ln_vals.iter().any(|v| v.is_infinite()), "expected inf in adaln");
        assert!(ln_vals.iter().any(|v| v.is_nan()), "expected NaN in adaln");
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
            for &(mean, inv, gain, bias, scale, shift) in &[
                (0.0f32, 1.0, -1.0, -0.0, 1.0, -0.0),
                (-0.0, 1.0, 1.0, -0.0, -1.0, -0.0),
                (0.37, 1.42, 0.85, -0.19, 1.13, 0.27),
                (0.0, f32::INFINITY, 1.0, 0.0, 1.0, 0.0),
                (f32::NAN, 1.0, 1.0, 0.0, 1.0, 0.0),
            ] {
                for has_film in [false, true] {
                    let mut got = input.clone();
                    let mut want = input.clone();
                    for y in &mut want {
                        *y = if has_film {
                            (((*y - mean) * inv) * gain + bias) * scale + shift
                        } else {
                            ((*y - mean) * inv) * gain + bias
                        };
                    }
                    bias_act_inplace(Some(UnaryOp::Gelu), -0.0, &mut want);
                    // SAFETY: `has_avx2()` checked at top of test.
                    unsafe {
                        if has_film {
                            group_gelu_plane_avx2::<true>(&mut got, mean, inv, gain, bias, scale, shift);
                        } else {
                            group_gelu_plane_avx2::<false>(&mut got, mean, inv, gain, bias, 0.0, 0.0);
                        }
                    }
                    assert_same_slice(&got, &want, &format!("plane_avx2 len={len} film={has_film} m={mean}"));
                }
            }

            let s: Vec<f32> = (0..len).map(|i| SPECIALS[(i * 3 + 5) % SPECIALS.len()]).collect();
            let t: Vec<f32> = (0..len).map(|i| SPECIALS[(i * 5 + 11) % SPECIALS.len()]).collect();
            for &(mean, inv) in &[(0.0f32, 1.0), (-0.0, 1.0), (-0.25, 1.75), (f32::NAN, 1.0)] {
                let mut got = input.clone();
                let mut want = input.clone();
                for k in 0..len {
                    want[k] = ((want[k] - mean) * inv) * (1.0 + s[k]) + t[k];
                }
                // SAFETY: `has_avx2()` checked at top of test.
                unsafe { adaln_row_avx2(&mut got, &s, &t, mean, inv) };
                assert_same_slice(&got, &want, &format!("adaln_avx2 len={len} m={mean}"));
            }
        }
    }
}
