//! Process a window of tokens through both bias-free SwiGLU projections.
//! Reuse packed weight panels and feed only the gate portion to the second product.

use super::gemm::{MIN_SPLIT_K, MR, NR, Operand, Strided, gemm_arows, with_scratch};
use super::{alloc_uninit, derived_key, f32s, snapshot_into};
use crate::backend::View;
use crate::{DType, Result, Tensor};
use rayon::prelude::*;
use std::sync::Arc;

const OP: &str = "swiglu_ffn";
const MAX_PANELS: usize = 6;

// The ordinary SiLU in swiglu_split uses a different exponential from the
// FMA convolution epilogue. Use the same elementwise approximation here.
fn gate_product(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2() && gate.len().is_multiple_of(8) {
        #[target_feature(enable = "avx2")]
        fn avx2(gate: &mut [f32], up: &[f32]) {
            use std::arch::x86_64::{_mm256_loadu_ps, _mm256_mul_ps, _mm256_storeu_ps};
            for (g, u) in gate.as_chunks_mut::<8>().0.iter_mut().zip(up.as_chunks::<8>().0) {
                // SAFETY: each array has exactly eight elements. The gate
                // is unique and disjoint from the up projection.
                unsafe {
                    let s = super::elementwise::silu_op8(_mm256_loadu_ps(g.as_ptr()));
                    _mm256_storeu_ps(g.as_mut_ptr(), _mm256_mul_ps(s, _mm256_loadu_ps(u.as_ptr())));
                }
            }
        }
        // SAFETY: AVX2 was detected above.
        return unsafe { avx2(gate, up) };
    }
    for (v, &r) in gate.iter_mut().zip(up) {
        *v = super::elementwise::silu(*v) * r;
    }
}

fn weights(v: &View<'_>, rows: usize, d: usize) -> Result<Arc<Vec<f32>>> {
    let raw = f32s(v, OP)?;
    let offset = v.layout.offset();
    Ok(v.derived(derived_key("SwiGLU linear NR panels", v.layout), || {
        let a = Strided::lhs(raw, offset, d, 1);
        let mut packed = vec![0.; rows.div_ceil(NR) * d * NR];
        for (p, dst) in packed.chunks_exact_mut(d * NR).enumerate() {
            let i = p * NR;
            a.pack(i, NR.min(rows - i), 0, d, NR, dst);
        }
        packed
    }))
}

/// Native F32 inference for the pair of bias-free projections
/// `down(silu(gate(x)) * up(x))` with shared gate and up storage.
/// Returns `None` to request the ordinary graph on unsupported inputs.
pub fn try_swiglu_ffn(x: &Tensor, gate_up: &Tensor, down: &Tensor) -> Result<Option<Tensor>> {
    if crate::is_grad_enabled()
        || x.rank() < 2
        || [x, gate_up, down].into_iter().any(|v| !v.device().is_cpu() || v.dtype() != DType::F32)
        || !gate_up.is_contiguous()
        || !down.is_contiguous()
        || x.same_storage(gate_up)
    {
        return Ok(None);
    }
    let [d, h] = down.dims() else { return Ok(None) };
    let (d, h) = (*d, *h);
    // Keep the same K reduction order as the unfused GEMMs.
    // Their long-reduction variant would sum partial buffers instead.
    if !(128..=512).contains(&d)
        || !(128..=1536).contains(&h)
        || d.max(h) >= MIN_SPLIT_K
        || x.dims().last() != Some(&d)
        || gate_up.dims() != [2 * h, d]
    {
        return Ok(None);
    }
    let m = x.numel() / d;
    if m < 64 || !m.is_multiple_of(NR) || x.numel() > (1 << 24) || !h.is_multiple_of(8) {
        return Ok(None);
    }
    // Snapshot even dense inputs so no tensor read lock crosses the
    // Rayon dispatch. Each worker reuses these rows for its output.
    let mut y = alloc_uninit(x.numel());
    // Keep only owned data between reads. A writer may update gate_up
    // from inside a down update, so waiting on down while holding the
    // gate_up lock would invert that lock order.
    x.with_view(|input| -> Result<()> {
        snapshot_into(f32s(&input, OP)?, input.layout, &mut y);
        Ok(())
    })?;
    let in_proj = gate_up.with_view(|w| weights(&w, 2 * h, d))?;
    let out_proj = down.with_view(|w| weights(&w, d, h))?;
    // Give each worker a whole number of micro-panels. Capping the
    // window bounds scratch per worker even for large token batches.
    let tile = MR * m.div_ceil(rayon::current_num_threads()).div_ceil(MR).clamp(1, MAX_PANELS);
    y.par_chunks_mut(tile * d).for_each(|block| {
        let t = block.len() / d;
        with_scratch(2 * t * h, |projected| {
            let mut ptrs = [std::ptr::null::<f32>(); MAX_PANELS * MR];
            let rows = &mut ptrs[..t];
            for (p, row) in rows.iter_mut().zip(block.chunks_exact(d)) {
                *p = row.as_ptr();
            }
            // Every A pointer borrows a complete row of d inputs.
            gemm_arows(t, 2 * h, d, rows, 0, &in_proj, NR * d, projected, 2 * h, false);
            for (p, row) in rows.iter_mut().zip(projected.chunks_exact_mut(2 * h)) {
                let (gate, up) = row.split_at_mut(h);
                gate_product(gate, up);
                *p = gate.as_ptr();
            }
            // Every A pointer now borrows h initialized values of the gate
            // product, disjoint from the output in the input snapshot.
            gemm_arows(t, d, h, rows, 0, &out_proj, NR * h, block, d, false);
        })
    });
    Tensor::from_vec(y, x.dims()).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::gemm::gemm;
    use crate::{no_grad, rng::Rng};

    fn linear(x: &Tensor, w: &Tensor) -> Result<Tensor> {
        let (d, k) = w.dims2()?;
        let n = x.numel() / k;
        let (a, b) = (x.to_vec::<f32>()?, w.to_vec::<f32>()?);
        let mut out = vec![0.; n * d];
        gemm(n, d, k, &Strided::lhs(&a, 0, k, 1), &Strided::rhs(&b, 0, 1, k), &mut out, d, false, true);
        Tensor::from_vec(out, [n, d])
    }

    fn check(x: &Tensor, a: &Tensor, b: &Tensor) -> Result<Vec<f32>> {
        let want = linear(&linear(x, a)?.swiglu_split()?, b)?;
        let got = try_swiglu_ffn(x, a, b)?.expect("eligible projection");
        assert_eq!(got.dims(), x.dims());
        let out = got.to_vec::<f32>()?;
        for (i, (u, v)) in out.iter().zip(want.to_vec::<f32>()?).enumerate() {
            assert_eq!(u.to_bits(), v.to_bits(), "mismatch at {i}: {u} vs {v}");
        }
        Ok(out)
    }

    #[test]
    fn k_block_tails_strides_and_workers_match_two_projection_graph() -> Result<()> {
        let mut rng = Rng::seed(5922);
        // Two reduction blocks on the input and three on the output. The
        // hidden width and output width end on different micro-panel tails.
        let (d, h) = (269, 680);
        let x = Tensor::randn([2, d, 40], 0., 1., &mut rng).transpose(1, 2)?;
        let saved = x.to_vec::<f32>()?;
        let a = Tensor::randn([2 * h, d], 0., 0.05, &mut rng);
        let b = Tensor::randn([d, h], 0., 0.03, &mut rng);
        assert!(try_swiglu_ffn(&x, &a, &b)?.is_none());
        let run = |t| {
            rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap().install(|| {
                let _ng = no_grad();
                check(&x, &a, &b)
            })
        };
        let y = run(1)?;
        assert_eq!(y, run(4)?);
        assert_eq!(saved, x.to_vec::<f32>()?);
        Ok(())
    }

    #[test]
    fn both_cached_projections_follow_storage_writes_and_view_offsets() -> Result<()> {
        let _ng = no_grad();
        let mut rng = Rng::seed(7028);
        let (d, h) = (128, 344);
        let x = Tensor::randn([64, d], 0., 0.5, &mut rng);
        let packed = Tensor::randn([4 * h, d], 0., 0.05, &mut rng);
        let a = packed.narrow(0, 0, 2 * h)?;
        let c = packed.narrow(0, 2 * h, 2 * h)?;
        let b = Tensor::randn([d, h], 0., 0.03, &mut rng);
        let y = check(&x, &a, &b)?;
        let z = check(&x, &c, &b)?;
        assert_ne!(y, z);
        a.copy_from(&c.contiguous()?.mul_scalar(0.5)?)?;
        assert_ne!(check(&x, &a, &b)?, y);
        b.copy_from(&Tensor::zeros(b.dims()))?;
        assert!(check(&x, &a, &b)?.iter().all(|&v| v == 0.));
        Ok(())
    }

    #[test]
    fn packed_panels_remain_usable_across_a_reverse_order_update() -> Result<()> {
        let _ng = no_grad();
        let d = 128;
        let x = Tensor::ones([64, d]);
        let gate = Tensor::ones([2 * d, d]);
        let down = Tensor::ones([d, d]);
        let first = gate.with_view(|v| weights(&v, 2 * d, d))?;
        let second = down.with_view(|v| weights(&v, d, d))?;
        down.update_f32(|v| {
            v.fill(0.5);
            gate.update_f32(|w| w.fill(0.))
        })??;
        // The prior reader can finish with its owned panels. A new one
        // sees the invalidated caches and the updated matrices.
        assert!(first.iter().chain(second.iter()).all(|&v| v == 1.));
        assert!(check(&x, &gate, &down)?.iter().all(|&v| v == 0.));
        Ok(())
    }

    #[test]
    fn unsupported_token_counts_and_views_fall_back() -> Result<()> {
        let _ng = no_grad();
        let (d, h) = (128, 344);
        let x = Tensor::zeros([80, d]);
        let a = Tensor::zeros([2 * h, d]);
        let b = Tensor::zeros([d, h]);
        for n in [0, 32, 70, 79] {
            assert!(try_swiglu_ffn(&x.narrow(0, 0, n)?, &a, &b)?.is_none());
        }
        assert!(try_swiglu_ffn(&x, &a, &Tensor::zeros([h, d]).t()?)?.is_none());
        assert!(try_swiglu_ffn(&x, &a.narrow(0, 0, 2 * h - 2)?, &Tensor::zeros([d, h - 1]))?.is_none());
        let huge = Tensor::zeros([1, d]).broadcast_to([NR + (1 << 24) / d, d])?;
        assert!(try_swiglu_ffn(&huge, &a, &b)?.is_none());
        assert!(try_swiglu_ffn(&x, &a, &b.to_dtype(DType::F16)?)?.is_none());
        assert!(try_swiglu_ffn(&x, &a.narrow(0, 0, h)?, &b)?.is_none());
        Ok(())
    }
}
