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
    transform(x, &stamp, d, eps, |row, out, mean, inv| {
        let start = row / tokens * d;
        let s = &scale[start..start + d];
        let t = &shift[start..start + d];
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            // SAFETY: `use_avx512` checked `has_avx512f()`.
            unsafe { adaln_row_avx512(out, s, t, mean, inv) };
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
    use crate::{NormAct, no_grad, rng::Rng};

    fn same(got: &Tensor, want: &Tensor) -> Result<()> {
        assert_eq!(got.dims(), want.dims());
        for (i, (a, b)) in got.to_vec::<f32>()?.into_iter().zip(want.to_vec::<f32>()?).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "mismatch at {i}: {a} vs {b}");
        }
        Ok(())
    }

    #[test]
    fn affine_group_normalization_uses_each_samples_strided_modulation() -> Result<()> {
        let mut rng = Rng::seed(82035);
        let x = Tensor::randn([3, 16, 15, 19], 0., 0.8, &mut rng).transpose(2, 3)?;
        let g = Tensor::randn([16], 1., 0.3, &mut rng);
        let b = Tensor::randn([16], 0., 0.3, &mut rng);
        let pair = Tensor::randn([3, 32], 0., 0.3, &mut rng);
        let a = pair.narrow(1, 0, 16)?;
        let t = pair.narrow(1, 16, 16)?;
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
            let direct = group_gelu(&x, 4, &g, &b, film.then_some((&a, &t)), 1e-4)?.unwrap();
            same(&direct, &reference)?;
            same(&run(film)?, &reference)?;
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
        let scale = pair.narrow(2, 127, 127)?;
        let shift = pair.narrow(2, 0, 127)?;
        let run = || x.layer_norm_adaln(None, None, Some(&scale), Some(&shift), 1e-5);
        let expected = run()?;
        assert!(adaln(&x, &scale, &shift, 1e-5)?.is_none());
        for threads in [1, 4] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(
                || -> Result<()> {
                    let _guard = no_grad();
                    same(&adaln(&x, &scale, &shift, 1e-5)?.unwrap(), &expected)?;
                    same(&run()?, &expected)
                },
            )?;
        }
        Ok(())
    }

    #[test]
    fn reject_stale_or_locked_tiles_and_handle_contiguous_offsets() -> Result<()> {
        let mut rng = Rng::seed(153);
        let input = Tensor::randn([3, 129, 256], 0., 1., &mut rng);
        let x = input.narrow(0, 1, 2)?;
        let scale = x.narrow(1, 0, 1)?;
        let shift = x.narrow(1, 128, 1)?;
        let expected = x.layer_norm_adaln(None, None, Some(&scale), Some(&shift), 1e-5)?;
        let _guard = no_grad();
        same(&adaln(&x, &scale, &shift, 1e-5)?.unwrap(), &expected)?;

        let stamp = generation(&x).unwrap();
        let old_version = x.storage_version();
        {
            let _write = input.cell().write_unversioned();
            assert!(generation(&x).is_none());
            assert!(copy_tile(&x, input.numel() / 3, &mut [0.]).is_none());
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
        let shape = [2, 15, 31, 41];
        let x = Tensor::randn(shape, 0., 1., &mut rng).mul_scalar(1e20)?;
        let g = Tensor::randn([15], 1., 0.05, &mut rng);
        let b = Tensor::randn([15], 0., 0.1, &mut rng);
        let s = Tensor::randn([2, 15, 1, 1], 0., 0.1, &mut rng);
        let t = Tensor::randn([2, 15], 0., 0.1, &mut rng);
        let run = |shift| x.group_norm_film_act(5, Some(&g), Some(&b), Some(&s), shift, 1e-5, NormAct::Gelu);
        let (want, one) = (run(Some(&t))?, run(None)?);
        for threads in [1, 4] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(
                || -> Result<()> {
                    let _guard = no_grad();
                    same(&run(Some(&t))?, &want)?;
                    same(&run(None)?, &one)
                },
            )?;
        }
        Ok(())
    }
}
