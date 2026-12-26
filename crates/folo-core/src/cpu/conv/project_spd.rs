//! FOLO v2 P2 projection. Pack each phase of the 2×2 fold directly into the
//! pointwise GEMM, preserving its order of accumulation and fused epilogue.

use std::sync::atomic::{AtomicBool, Ordering};

use super::{for_each_image, shifted::deint8_even_odd};
use crate::cpu::gemm::{self, BiasAct, MR, NR, Operand};
use crate::cpu::{alloc_uninit, derived_key, f32s, has_avx2_fma, recycle};
use crate::ops::try_with_views_dyn;
use crate::{CpuStorage, DType, Result, Storage, Tensor, UnaryOp};

/// Try the native CPU F32 no-grad projection of a 2×2 space-to-depth view
/// with a dense 1×1 weight, bias and SiLU. On `None` use the ordinary two ops.
pub fn try_project_spd2x_silu(x: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Option<Tensor>> {
    let inputs = [x, weight, bias];
    if crate::is_grad_enabled()
        || !has_avx2_fma()
        || inputs.iter().any(|t| !t.device().is_cpu() || t.dtype() != DType::F32)
    {
        return Ok(None);
    }
    let &[batch, c, h, w] = x.dims() else { return Ok(None) };
    let (oh, ow) = (h / 2, w / 2);
    let Some(n) = oh.checked_mul(ow) else { return Ok(None) };
    if batch == 0
        || !matches!(c, 32 | 64 | 96 | 128 | 160)
        || !h.is_multiple_of(2)
        || !w.is_multiple_of(16)
        || n < 256
        || !n.is_multiple_of(NR)
        || batch
            .checked_mul(c)
            .and_then(|v| v.checked_mul(n))
            .is_none_or(|v| v > isize::MAX as usize / (4 * size_of::<f32>()))
        || weight.dims() != [c, 4 * c, 1, 1]
        || bias.dims() != [c]
    {
        return Ok(None);
    }
    let [Some(xr), Some(wr), Some(br)] = inputs.map(|t| t.layout().contiguous_range()) else {
        return Ok(None);
    };

    // The three views can alias. Collect the cached weights, bias and P2's
    // write generation under one set of nonblocking guards, then release them
    // before allocating the pooled output or scheduling any work.
    let k = 4 * c;
    let mut b = [0.; 160];
    let params = try_with_views_dyn(&inputs, |v| {
        const OP: &str = "project_spd2x_silu";
        f32s(&v[0], OP).ok()?.get(xr.clone())?;
        let w = f32s(&v[1], OP).ok()?.get(wr)?;
        b[..c].copy_from_slice(f32s(&v[2], OP).ok()?.get(br)?);
        let packed = v[1].derived(derived_key(OP, v[1].layout), || {
            let mut a = vec![0.; c.div_ceil(MR) * MR * k];
            gemm::pack_a_panels_into(w, 0, c, k, &mut a);
            a
        });
        Some((packed, x.cell().write_generation()))
    });
    let Some((a, generation)) = params.flatten() else { return Ok(None) };
    let epi = BiasAct { bias: Some(&b[..c]), act: Some(UnaryOp::Silu) };
    let raced = AtomicBool::new(false);
    let mut out = alloc_uninit(batch * c * n);
    for_each_image(&mut out, c * n, batch, 0, |img, dst, threads| {
        let offset = xr.start + img * k * n;
        let rhs = Folded { x, generation, offset, c, ow, n, raced: &raced };
        gemm::gemm_ex_packed_a(c, n, k, &a, &rhs, dst, n, false, threads, Some(epi));
    });
    if raced.load(Ordering::Relaxed) || x.cell().write_generation() != generation {
        recycle(out);
        return Ok(None);
    }
    Tensor::from_vec(out, [batch, c, oh, ow]).map(Some)
}

struct Folded<'a> {
    x: &'a Tensor,
    generation: u64,
    offset: usize,
    c: usize,
    ow: usize,
    n: usize,
    raced: &'a AtomicBool,
}

impl Operand for Folded<'_> {
    fn pack(&self, j: usize, w: usize, k0: usize, kc: usize, width: usize, dst: &mut [f32]) {
        assert_eq!((w, width), (NR, NR));
        let dst = &mut dst[..kc * NR];
        // Only this leaf holds an input guard. GEMM cannot abort midway, so
        // supply a valid panel on contention and discard the entire result.
        if let Some(guard) = self.x.cell().try_read()
            && self.x.cell().write_generation() == self.generation
            && let Storage::Cpu(CpuStorage::F32(data)) = &*guard
        {
            let x = &data[self.offset..][..self.c * 4 * self.n];
            // SAFETY: runtime-checked AVX2 and full panels of 16 sites.
            unsafe { self.pack_avx2(x, j, k0, kc, dst) };
        } else {
            dst.fill(0.);
            self.raced.store(true, Ordering::Relaxed);
        }
    }
}

impl Folded<'_> {
    #[target_feature(enable = "avx2")]
    unsafe fn pack_avx2(&self, x: &[f32], j: usize, k0: usize, kc: usize, dst: &mut [f32]) {
        use std::arch::x86_64::_mm256_storeu_ps;
        const { assert!(NR == 16) };
        let c = self.c;
        // The two eight-site halves may lie on different output rows.
        let start = |p: usize| 2 * (p + p / self.ow * self.ow);
        for dy in k0 / (2 * c)..(k0 + kc).div_ceil(2 * c) {
            let row = dy * 2 * self.ow;
            let (lo, hi) = (start(j) + row, start(j + 8) + row);
            for (i, plane) in x.chunks_exact(4 * self.n).enumerate() {
                // Phase-major K is [top left, top right, bottom left, bottom
                // right]. A KC boundary may separate the two column phases.
                let even = dy * 2 * c + i;
                // SAFETY: ow is a multiple of eight, so each half reads
                // exactly 16 floats from a single row. Each destination row
                // is a full 16-site panel within this K block.
                unsafe {
                    let (e0, o0) = deint8_even_odd(plane[lo..][..16].as_ptr());
                    let (e1, o1) = deint8_even_odd(plane[hi..][..16].as_ptr());
                    for (k, a, b) in [(even, e0, e1), (even + c, o0, o1)] {
                        if (k0..k0 + kc).contains(&k) {
                            let d = dst[(k - k0) * NR..][..NR].as_mut_ptr();
                            _mm256_storeu_ps(d, a);
                            _mm256_storeu_ps(d.add(8), b);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Conv2dParams, no_grad, rng::Rng};

    #[test]
    fn matches_the_two_ops_across_batches_rows_and_k_blocks() -> Result<()> {
        if !has_avx2_fma() {
            return Ok(());
        }
        let mut rng = Rng::seed(4071);
        let pools = [1, 4].map(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap());
        // 24 output columns split a panel between two rows. K = 384 and
        // 640 split phases between KC blocks, while K = 512 ends on a boundary.
        for (batch, c, h, w) in
            [(1, 32, 32, 32), (2, 64, 32, 48), (1, 96, 24, 48), (1, 128, 32, 32), (2, 160, 24, 48)]
        {
            let len = batch * c * h * w;
            // All inputs alias, with unaligned storage offsets and overlapping values.
            let base = Tensor::randn([len + 3], 0., 0.2, &mut rng);
            let x = base.narrow(0, 3, len)?.reshape([batch, c, h, w])?;
            let weight = base.narrow(0, 1, 4 * c * c)?.reshape([c, 4 * c, 1, 1])?;
            let bias = base.narrow(0, 2, c)?;
            let _guard = no_grad();
            let reference = x.space_to_depth_2x2()?.conv2d_act(
                &weight,
                Some(&bias),
                &Conv2dParams::default(),
                Some(UnaryOp::Silu),
            )?;
            let expected = reference.to_vec::<f32>()?;
            for pool in &pools {
                let actual = pool
                    .install(|| {
                        let _guard = no_grad();
                        try_project_spd2x_silu(&x, &weight, &bias)
                    })?
                    .expect("eligible");
                assert_eq!(actual.dims(), reference.dims());
                for (i, (a, e)) in actual.to_vec::<f32>()?.iter().zip(&expected).enumerate() {
                    assert_eq!(a.to_bits(), e.to_bits(), "{batch}x{c}x{h}x{w} index {i}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn incompatible_inputs_gradients_and_busy_storage_decline() -> Result<()> {
        let x = Tensor::zeros([1, 64, 32, 32]).requires_grad_();
        let weight = Tensor::zeros([64, 256, 1, 1]);
        let bias = Tensor::zeros([64]);
        let run = |x: &Tensor| try_project_spd2x_silu(x, &weight, &bias);
        assert!(run(&x)?.is_none());
        let _guard = no_grad();
        assert!(run(&x.transpose(2, 3)?)?.is_none());
        assert!(run(&x.to_dtype(DType::F16)?)?.is_none());
        assert!(run(&Tensor::zeros([1, 64, 33, 32]))?.is_none());
        assert!(run(&Tensor::zeros([1, 64, 32, 34]))?.is_none());
        assert!(run(&Tensor::zeros([1, 64, 8, 16]))?.is_none());
        assert!(try_project_spd2x_silu(&x, &weight, &weight)?.is_none());
        for t in [&x, &weight, &bias] {
            let _writer = t.cell().write();
            assert!(run(&x)?.is_none());
        }
        Ok(())
    }

    #[test]
    fn stale_input_generation_rejects_the_panel_even_for_unversioned_writes() {
        let x = Tensor::zeros([1, 64, 32, 32]);
        let raced = AtomicBool::new(false);
        let rhs = Folded {
            x: &x,
            generation: x.cell().write_generation(),
            offset: 0,
            c: 64,
            ow: 16,
            n: 256,
            raced: &raced,
        };
        drop(x.cell().write_unversioned());
        let mut panel = vec![1.; 256 * NR];
        rhs.pack(0, NR, 0, 256, NR, &mut panel);
        assert!(raced.load(Ordering::Relaxed));
        assert!(panel.iter().all(|&v| v == 0.));
    }
}
