//! Packed right-hand panels shared by small conditioning projections and SwiGLU.

use super::gemm::{NR, Operand, Strided, gemm_arows};
use super::{derived_key, f32s};
use crate::backend::View;
use crate::{DType, Layout, Result, Tensor};
use std::sync::{Arc, OnceLock};

struct Panels {
    layout: Layout,
    data: OnceLock<Arc<Vec<f32>>>,
}

// Called under the weight read lock. A write clears the entire derived entry,
// including a first-use marker. The serial pack must not dispatch Rayon here.
fn panels(v: &View<'_>, defer: bool) -> Result<Option<Arc<Vec<f32>>>> {
    let raw = f32s(v, "linear panels")?;
    debug_assert!(v.layout.is_contiguous() && v.layout.fits(raw.len()));
    let [n, k] = *v.layout.dims() else { unreachable!("validated matrix") };
    let mut first = false;
    let slot = v.derived(derived_key("linear NR panels", v.layout), || {
        first = true;
        Panels { layout: v.layout.clone(), data: OnceLock::new() }
    });
    let pack = || {
        let a = Strided::lhs(raw, v.layout.offset(), k, 1);
        let mut packed = vec![0.; n.div_ceil(NR) * k * NR];
        a.pack_panels(0, n, 0, k, &mut packed);
        Arc::new(packed)
    };
    // A hash collision must never substitute a different view of the same storage.
    if slot.layout != *v.layout {
        return Ok((!defer).then(pack));
    }
    if defer && first {
        return Ok(None);
    }
    Ok(Some(slot.data.get_or_init(pack).clone()))
}

pub(super) fn weights(v: &View<'_>) -> Result<Arc<Vec<f32>>> {
    Ok(panels(v, false)?.expect("eager packing"))
}

/// Try `x * weight.T` for one or two rows of native F32 inference, before bias.
/// Returns `false` without writing `out` on the first use of an uncached weight layout,
/// on an intervening weight write, or on unsupported inputs.
pub fn try_linear_rows(x: &Tensor, weight: &Tensor, out: &mut [f32]) -> Result<bool> {
    try_linear_rows_with(x, weight, out, || {})
}

#[inline(always)]
fn try_linear_rows_with(
    x: &Tensor,
    weight: &Tensor,
    out: &mut [f32],
    before_x: impl FnOnce(),
) -> Result<bool> {
    let [n, k] = *weight.dims() else { return Ok(false) };
    // Nano time, action, fusion, FiLM and AdaLN projections. At most 1.5 MiB
    // per view, one KC block, no output padding or long-reduction split.
    if !matches!((k, n), (128, 256) | (256, 256 | 512 | 1536))
        || x.dims().last() != Some(&k)
        || !matches!(x.numel() / k, 1 | 2)
        || out.len() != x.numel() / k * n
        || crate::is_grad_enabled()
        || !weight.is_contiguous()
        || x.same_storage(weight)
        || [x, weight].iter().any(|t| !t.device().is_cpu() || t.dtype() != DType::F32)
    {
        return Ok(false);
    }
    let (packed, generation) = weight.with_view(|v| (panels(&v, true), weight.storage_write_generation()));
    let Some(packed) = packed? else { return Ok(false) };
    before_x();
    // Avoid nested reads. Check that both operands coexisted while x is locked.
    x.with_f32_slice(|xs| {
        if weight.storage_write_generation() != generation {
            return false;
        }
        let mut ptrs = [xs.as_ptr(); 2];
        if xs.len() == 2 * k {
            ptrs[1] = xs[k..].as_ptr();
        }
        // Each pointer borrows a complete row of k values until this serial call returns.
        gemm_arows(xs.len() / k, n, k, &ptrs, 0, &packed, NR * k, out, n, false);
        true
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::gemm::gemm;
    use crate::cpu::test_support::{assert_bits_eq, to_f32};
    use crate::{no_grad, rng::Rng};

    fn check(x: &Tensor, w: &Tensor, hit: bool) -> Result<()> {
        let (n, k) = w.dims2()?;
        let m = x.numel() / k;
        let mut out = vec![f32::NAN; m * n];
        assert_eq!(try_linear_rows(x, w, &mut out)?, hit);
        if hit {
            let (a, b) = (to_f32(x), to_f32(w));
            let mut reference = vec![0.; out.len()];
            gemm(
                m,
                n,
                k,
                &Strided::lhs(&a, 0, k, 1),
                &Strided::rhs(&b, 0, 1, k),
                &mut reference,
                n,
                false,
                true,
            );
            assert_bits_eq(&out, &reference, "cached projection");
        } else {
            assert!(out.iter().all(|x| x.is_nan()));
        }
        Ok(())
    }

    #[test]
    fn admission_follows_views_and_partial_writes() -> Result<()> {
        let mut rng = Rng::seed(472);
        let w = Tensor::randn([3072, 256], 0., 0.05, &mut rng);
        let (a, b) = (w.narrow(0, 0, 1536)?, w.narrow(0, 1536, 1536)?);
        let x = Tensor::randn([256, 2], 0., 1., &mut rng).t()?;
        let row = x.narrow(0, 1, 1)?.reshape([256])?;
        check(&row, &a, false)?; // grad mode cannot even prime the cache
        let _ng = no_grad();
        check(&row, &a, false)?;
        check(&x, &a, true)?;
        check(&x, &b, false)?;
        check(&row, &b, true)?;
        check(&row, &a, true)?;
        w.narrow(0, 1535, 2)?.narrow(1, 5, 10)?.fill_assign(0.7)?;
        for view in [&a, &b] {
            check(&x, view, false)?;
            check(&x, view, true)?;
        }
        Ok(())
    }

    #[test]
    fn swiglu_and_linear_share_the_same_panels_in_both_orders() -> Result<()> {
        let (_ng, mut rng) = (no_grad(), Rng::seed(384));
        let x = Tensor::randn([64, 256], 0., 1., &mut rng);
        let row = x.narrow(0, 0, 1)?;
        let gate = Tensor::randn([512, 256], 0., 0.05, &mut rng);
        let down = Tensor::randn([256, 256], 0., 0.05, &mut rng);
        check(&row, &gate, false)?;
        check(&row, &gate, true)?;
        let before = gate.with_view(|v| panels(&v, true))?.unwrap();
        let y = crate::cpu::try_swiglu_ffn(&x, &gate, &down)?.unwrap();
        check(&row, &down, true)?;
        assert!(Arc::ptr_eq(&before, &gate.with_view(|v| weights(&v))?));
        down.narrow(0, 0, 1)?.fill_assign(0.)?;
        check(&row, &down, false)?;
        let z = crate::cpu::try_swiglu_ffn(&x, &gate, &down)?.unwrap();
        check(&row, &down, true)?;
        assert_ne!(to_f32(&y), to_f32(&z));
        assert!(to_f32(&z).as_chunks::<256>().0.iter().all(|r| r[0] == 0.));
        Ok(())
    }

    #[test]
    fn unsupported_calls_do_not_admit_or_write() -> Result<()> {
        let (_ng, x, w) = (no_grad(), Tensor::ones([1, 256]), Tensor::ones([256, 256]));
        let qkv = Tensor::ones([768, 256]);
        for _ in 0..2 {
            check(&Tensor::zeros([3, 256]), &w, false)?;
            check(&Tensor::zeros([64, 256]), &w, false)?;
            check(&x, &qkv, false)?;
            check(&x, &w.t()?, false)?;
            check(&w.narrow(0, 0, 1)?, &w, false)?;
            check(&x.to_dtype(DType::F16)?, &w, false)?;
            assert!(!try_linear_rows(&x, &w, &mut [0.; 255])?);
        }
        check(&x, &w, false)?;
        check(&x, &w, true)?;
        Ok(())
    }

    #[test]
    fn all_eligible_shapes_match_gemm_for_one_and_two_rows() -> Result<()> {
        let (_ng, mut rng) = (no_grad(), Rng::seed(619));
        for (k, n) in [(128, 256), (256, 256), (256, 512), (256, 1536)] {
            let w = Tensor::randn([n, k], 0., 0.05, &mut rng);
            let x1 = Tensor::randn([1, k], 0., 1., &mut rng);
            let x2 = Tensor::randn([2, k], 0., 1., &mut rng);
            check(&x1, &w, false)?;
            check(&x1, &w, true)?;
            check(&x2, &w, true)?;
        }
        Ok(())
    }

    #[test]
    fn intervening_weight_write_bails_out_without_writing_output() -> Result<()> {
        let (_ng, mut rng) = (no_grad(), Rng::seed(809));
        let w = Tensor::randn([256, 128], 0., 0.05, &mut rng);
        let x = Tensor::randn([2, 128], 0., 1., &mut rng);
        // Warm the packed panels first so the generation guard is reached.
        check(&x, &w, false)?;
        check(&x, &w, true)?;

        let mut out = vec![f32::NAN; 2 * 256];
        let hit = try_linear_rows_with(&x, &w, &mut out, || {
            w.narrow(0, 0, 1).unwrap().fill_assign(0.75).unwrap();
        })?;
        assert!(!hit);
        assert!(out.iter().all(|v| v.is_nan()));

        // The intervening write also cleared the derived cache, so the next call re-primes
        // and the following call computes with the updated weights.
        check(&x, &w, false)?;
        check(&x, &w, true)?;
        Ok(())
    }
}
