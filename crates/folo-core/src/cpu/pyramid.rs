//! Reuse the coarse prefix of a 1×1 projection after 2× nearest-neighbor expansion.
//! A full K block contributes a separately rounded sum. A partial block must
//! seed the registers before the first product on the finer grid.

use std::sync::atomic::{AtomicBool, Ordering};

use super::gemm::{self, BiasAct, KC, Operand, Strided};
use super::{PooledSlice, alloc_uninit, f32s, pool, recycle, snapshot_into};
use crate::{DType, Result, Tensor, UnaryOp};

// Splitting a parallel GEMM introduces an extra synchronization. Require at
// least one parallel GEMM's worth of saved work per worker (three copies of
// the prefix). A serial projection doesn't have this scheduling cost.
fn worth_splitting(out: usize, n: usize, lo: usize, cin: usize, threads: usize) -> bool {
    threads == 1
        || gemm::gemm_flops(out, n, cin) < gemm::PAR_FLOPS
        || gemm::gemm_flops(out, n / 4, lo).saturating_mul(3) >= gemm::PAR_FLOPS.saturating_mul(threads)
}

/// Fused batch-one F32 inference on CPU. Returns `None` when the caller should use
/// `conv2d_act_cat(&[&coarse.upsample_nearest2d(2)?, fine], …)` instead. The kernel is
/// pointwise, with unit stride and no padding. The bias and activation apply exactly once.
/// A parallel projection can decline if it saves too little work per worker.
pub fn try_project_upcat2x(
    coarse: &Tensor,
    fine: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    act: Option<UnaryOp>,
) -> Result<Option<Tensor>> {
    let ts = [coarse, fine, weight, bias];
    if crate::is_grad_enabled() || ts.iter().any(|t| !t.device().is_cpu() || t.dtype() != DType::F32) {
        return Ok(None);
    }
    let ([1, lo, h, w], [1, hi, fh, fw], [out, cin, 1, 1]) = (coarse.dims(), fine.dims(), weight.dims())
    else {
        return Ok(None);
    };
    let (lo, hi, h, w, fh, fw, out, cin) = (*lo, *hi, *h, *w, *fh, *fw, *out, *cin);
    let Some(n) = fh.checked_mul(fw) else { return Ok(None) };
    // The prefix must end at a normal GEMM K block boundary or stay in one block
    // with the suffix. Restrict continuation to full-width, non-tiny tiles.
    if lo == 0
        || hi == 0
        || out == 0
        || h == 0
        || w == 0
        || lo > KC
        || hi > KC
        || lo + hi != cin
        || bias.dims() != [out]
        || h.checked_mul(2) != Some(fh)
        || w.checked_mul(2) != Some(fw)
        || (lo != KC && cin > KC)
        || out > lo
        || n < 256
        || !n.is_multiple_of(gemm::NR)
        || out.checked_mul(n).is_none_or(|elems| elems > isize::MAX as usize / size_of::<f32>())
    {
        return Ok(None);
    }
    let threads = rayon::current_num_threads();
    if !worth_splitting(out, n, lo, cin, threads) {
        return Ok(None);
    }
    let Some(ProjectionInputs { x, y, wt, b, .. }) = projection_inputs(coarse, fine, None, weight, bias)?
    else {
        return Ok(None);
    };
    let failed = AtomicBool::new(false);
    let mut prefix = alloc_uninit(out * h * w);
    let a = Strided::lhs(&wt, 0, cin, 1);
    let rhs = x.rhs(0, h * w, &failed);
    gemm::gemm_ex(out, h * w, lo, &a, &rhs, &mut prefix, h * w, false, threads, None);
    let mut dst = pool::upsample_nearest2d(&prefix, (out, h, w), [2, 2]);
    recycle(prefix);
    let a = Strided::lhs(&wt, lo, cin, 1);
    let rhs = y.rhs(0, n, &failed);
    let epi = BiasAct { bias: Some(&b), act };
    // A complete block is normally rounded separately, then added to the
    // preceding partial sum. Inside a block the suffix must instead start
    // with the partial sum in the accumulator, before its first FMA.
    if lo == KC {
        gemm::gemm_ex(out, n, hi, &a, &rhs, &mut dst, n, true, threads, Some(epi));
    } else {
        gemm::gemm_continue(out, n, hi, &a, &rhs, &mut dst, threads, epi);
    }
    if failed.into_inner() {
        recycle(dst);
        return Ok(None);
    }
    Tensor::from_vec(dst, [1, out, fh, fw]).map(Some)
}

// Keep contiguous feature maps in place. Each GEMM packing task takes a
// short, non-blocking read and checks the generation captured with the
// weights. No guard crosses a Rayon dispatch, even on a view of the skip.
enum Grid<'a> {
    Direct(&'a Tensor, u64),
    Copy(PooledSlice<'static>),
}

impl Grid<'_> {
    fn read(&self, f: impl FnOnce(&[f32])) -> Option<()> {
        match self {
            Self::Copy(buf) => f(buf),
            Self::Direct(t, generation) => {
                let guard = t.cell().try_read()?;
                if t.cell().write_generation() != *generation {
                    return None;
                }
                let data = guard.as_cpu(OP).ok()?.as_f32(OP).ok()?;
                f(data.get(t.layout().contiguous_range()?)?);
            }
        }
        Some(())
    }

    fn rhs<'a>(&'a self, start: usize, stride: usize, failed: &'a AtomicBool) -> GridRhs<'a> {
        GridRhs { grid: self, start, stride, failed }
    }
}

struct GridRhs<'a> {
    grid: &'a Grid<'a>,
    start: usize,
    stride: usize,
    failed: &'a AtomicBool,
}

impl GridRhs<'_> {
    fn with_panel(&self, dst: &mut [f32], pack: impl FnOnce(Strided<'_>, &mut [f32])) {
        let ok = self.grid.read(|xs| pack(Strided::rhs(xs, self.start * self.stride, self.stride, 1), dst));
        if ok.is_none() {
            // The GEMM will finish the tile. Do not feed it stale scratch
            // data, and discard the whole projection when workers join.
            dst.fill(0.);
            self.failed.store(true, Ordering::Relaxed);
        }
    }
}

impl Operand for GridRhs<'_> {
    fn pack(&self, o0: usize, w: usize, k0: usize, kc: usize, width: usize, dst: &mut [f32]) {
        self.with_panel(dst, |b, dst| b.pack(o0, w, k0, kc, width, dst));
    }

    fn pack_panels_strided(
        &self,
        o0: usize,
        w: usize,
        k0: usize,
        kc: usize,
        pstride: usize,
        dst: &mut [f32],
    ) {
        self.with_panel(dst, |b, dst| b.pack_panels_strided(o0, w, k0, kc, pstride, dst));
    }
}

const OP: &str = "project_upcat2x";

struct ProjectionInputs<'a> {
    x: Grid<'a>,
    y: Grid<'a>,
    tail: Option<Grid<'a>>,
    wt: PooledSlice<'static>,
    b: PooledSlice<'static>,
}

fn projection_inputs<'a>(
    coarse: &'a Tensor,
    fine: &'a Tensor,
    detail: Option<&'a Tensor>,
    weight: &'a Tensor,
    bias: &'a Tensor,
) -> Result<Option<ProjectionInputs<'a>>> {
    // Allocate before locking. Even pool allocation can invoke Rayon.
    let mut scratch = [Some(coarse), Some(fine), detail]
        .map(|t| t.filter(|x| !x.is_contiguous()).map(|x| alloc_uninit(x.numel())));
    let mut wt = alloc_uninit(weight.numel());
    let mut b = alloc_uninit(bias.numel());
    let ts = [coarse, fine, detail.unwrap_or(fine), weight, bias];
    crate::ops::try_with_views_dyn(&ts, |views| {
        let mut grid = |i: usize| -> Result<Grid<'a>> {
            let data = f32s(&views[i], OP)?;
            if let Some(mut buf) = scratch[i].take() {
                snapshot_into(data, views[i].layout, &mut buf);
                Ok(Grid::Copy(PooledSlice::Owned(buf)))
            } else {
                Ok(Grid::Direct(ts[i], ts[i].cell().write_generation()))
            }
        };
        snapshot_into(f32s(&views[3], OP)?, views[3].layout, &mut wt);
        snapshot_into(f32s(&views[4], OP)?, views[4].layout, &mut b);
        Ok(ProjectionInputs {
            x: grid(0)?,
            y: grid(1)?,
            tail: detail.map(|_| grid(2)).transpose()?,
            wt: PooledSlice::Owned(wt),
            b: PooledSlice::Owned(b),
        })
    })
    .transpose()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_dup_row2_avx2(src: &[f32], a: &mut [f32], b: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    let (sc, _) = src.as_chunks::<8>();
    for (idx, s) in sc.iter().enumerate() {
        // SAFETY: `s` holds 8 floats; caller asserted `a` and `b` hold `2 * src.len()` floats.
        unsafe {
            let sv = _mm256_loadu_ps(s.as_ptr());
            let lo = _mm256_unpacklo_ps(sv, sv);
            let hi = _mm256_unpackhi_ps(sv, sv);
            let d0 = _mm256_permute2f128_ps::<0x20>(lo, hi);
            let d1 = _mm256_permute2f128_ps::<0x31>(lo, hi);
            let pa = a.as_mut_ptr().add(idx * 16);
            _mm256_storeu_ps(pa, _mm256_add_ps(_mm256_loadu_ps(pa), d0));
            _mm256_storeu_ps(pa.add(8), _mm256_add_ps(_mm256_loadu_ps(pa.add(8)), d1));
            let pb = b.as_mut_ptr().add(idx * 16);
            _mm256_storeu_ps(pb, _mm256_add_ps(_mm256_loadu_ps(pb), d0));
            _mm256_storeu_ps(pb.add(8), _mm256_add_ps(_mm256_loadu_ps(pb.add(8)), d1));
        }
    }
    sc.len() * 8
}

#[inline]
fn add_dup_row2(src: &[f32], a: &mut [f32], b: &mut [f32]) {
    assert!(a.len() == 2 * src.len() && b.len() == 2 * src.len());
    #[cfg(target_arch = "x86_64")]
    let done = if src.len() >= 8 && super::has_avx2() {
        // SAFETY: AVX2 detected above and lengths asserted.
        unsafe { add_dup_row2_avx2(src, a, b) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for ((&v, left), right) in
        src[done..].iter().zip(a[2 * done..].as_chunks_mut::<2>().0).zip(b[2 * done..].as_chunks_mut::<2>().0)
    {
        left[0] += v;
        left[1] += v;
        right[0] += v;
        right[1] += v;
    }
}

/// Add each coarse pixel of `prefix` (`[rows, w]`) into its `2 x 2` fine block in `dst` (`[rows, 2, 2*w]`).
fn upsample_add2x(prefix: &[f32], dst: &mut [f32], w: usize, par: bool) {
    let fine_pair = 4 * w;
    assert_eq!(dst.len(), prefix.len() * 4);
    assert!(w > 0 && prefix.len().is_multiple_of(w));
    let rows_per_task = (super::CHUNK / fine_pair).max(1);
    super::run_par_chunks(dst, rows_per_task * fine_pair, par && dst.len() >= super::PAR_MIN, |t, chunk| {
        let r0 = t * rows_per_task;
        let rows = chunk.len() / fine_pair;
        let src_rows = &prefix[r0 * w..(r0 + rows) * w];
        for (src, pair) in src_rows.chunks_exact(w).zip(chunk.chunks_exact_mut(fine_pair)) {
            let (a, b) = pair.split_at_mut(2 * w);
            add_dup_row2(src, a, b);
        }
    });
}

/// CPU projection of one or two images with bias, SiLU and an optional full-resolution
/// detail input. The logical input order is `[nearest 2× coarse, fine, detail]`.
/// Returns `None` when the caller should expand and project as usual.
pub fn try_project_upcat2x_silu(
    coarse: &Tensor,
    fine: &Tensor,
    detail: Option<&Tensor>,
    weight: &Tensor,
    bias: &Tensor,
) -> Result<Option<Tensor>> {
    let ([batch, lo, h, w], [f_batch, hi, fh, fw], [out, cin, 1, 1]) =
        (coarse.dims(), fine.dims(), weight.dims())
    else {
        return Ok(None);
    };
    if batch != f_batch || !(1..=2).contains(batch) {
        return Ok(None);
    }
    let batch = *batch;
    let (lo, hi, h, w, fh, fw, out, cin) = (*lo, *hi, *h, *w, *fh, *fw, *out, *cin);
    // Retain the short two-input kernel, including its browser coverage.
    if batch == 1 && detail.is_none() && (cfg!(target_arch = "wasm32") || cin <= KC || (lo == KC && hi < KC))
    {
        return try_project_upcat2x(coarse, fine, weight, bias, Some(UnaryOp::Silu));
    }
    if cfg!(target_arch = "wasm32")
        || crate::is_grad_enabled()
        || [coarse, fine, weight, bias]
            .into_iter()
            .chain(detail)
            .any(|t| !t.device().is_cpu() || t.dtype() != DType::F32)
    {
        return Ok(None);
    }
    let Some(area) = h.checked_mul(w) else { return Ok(None) };
    if !(64..=6400).contains(&area)
        || fh != 2 * h
        || fw != 2 * w
        || !(4 * area).is_multiple_of(gemm::NR)
        || out == 0
        || out > lo
        || hi == 0
        || lo > cin
        || hi > cin - lo
        || cin >= gemm::MIN_SPLIT_K
        || bias.dims() != [out]
    {
        return Ok(None);
    }
    let extra = cin - lo - hi;
    // A separate detail projection must start on a K block boundary.
    match detail {
        Some(t) if extra > 0 && (lo + hi).is_multiple_of(KC) && t.dims() == [batch, extra, fh, fw] => {}
        None if extra == 0 => {}
        _ => return Ok(None),
    }
    let n = area * 4;
    // Parallelize by image first, sharing the weight snapshot. Bound the
    // worker budget of each nested GEMM as in a batched pointwise convolution.
    let workers = rayon::current_num_threads();
    let threads = workers.div_ceil(batch);
    let full = lo / KC * KC;
    let partial = lo - full;
    let shared = if partial == 0 { 0 } else { (KC - partial).min(hi) };
    if full != 0 && shared == hi && extra == 0 || !worth_splitting(out, n, lo, cin, threads) {
        return Ok(None);
    }
    // Packing and expanding compete with the saved products on small grids.
    // A full-width output can cost more to snapshot than its coarse feature
    // map. An unfinished dot also needs a separate pass on the fine grid.
    if (out == lo && area < out) || (batch == 1 && threads > 4 && full == 0) {
        return Ok(None);
    }
    let Some(ProjectionInputs { x, y, wt, b, tail }) = projection_inputs(coarse, fine, detail, weight, bias)?
    else {
        return Ok(None);
    };
    let failed = AtomicBool::new(false);
    let lhs = |k| Strided::lhs(&wt, k, cin, 1);
    let project = |k, count| {
        let a = lhs(k);
        let mut v = alloc_uninit(batch * out * area);
        super::run_par_chunks(&mut v, out * area, workers > 1, |i, dst| {
            let rhs = x.rhs(i * lo + k, area, &failed);
            gemm::gemm_ex(out, area, count, &a, &rhs, dst, area, false, threads, None);
        });
        v
    };
    let epi = BiasAct { bias: Some(&b), act: Some(UnaryOp::Silu) };
    let expand = |values: Vec<f32>| {
        let result = pool::upsample_nearest2d(&values, (batch * out, h, w), [2, 2]);
        recycle(values);
        result
    };
    // Each complete K block is rounded before adding it to the running sum.
    // When one block straddles the resize, seed its accumulators with the
    // last coarse products, then add the earlier blocks only after that dot.
    let mut dst = if partial == 0 {
        expand(project(0, full))
    } else {
        let mut dst = expand(project(full, partial));
        let finish = if shared == hi && extra == 0 { epi } else { BiasAct { bias: None, act: None } };
        super::run_par_chunks(&mut dst, out * n, workers > 1, |i, dst| {
            let fine_grid = y.rhs(i * hi, n, &failed);
            gemm::gemm_continue(out, n, shared, &lhs(lo), &fine_grid, dst, threads, finish);
        });
        if full != 0 {
            let prefix = project(0, full);
            upsample_add2x(&prefix, &mut dst, w, workers > 1);
            recycle(prefix);
        }
        dst
    };
    if hi > shared || tail.is_some() {
        super::run_par_chunks(&mut dst, out * n, workers > 1, |i, dst| {
            if hi > shared {
                let fine_grid = y.rhs(i * hi + shared, n, &failed);
                let last = tail.is_none().then_some(epi);
                gemm::gemm_ex(
                    out,
                    n,
                    hi - shared,
                    &lhs(lo + shared),
                    &fine_grid,
                    dst,
                    n,
                    true,
                    threads,
                    last,
                );
            }
            if let Some(t) = &tail {
                let rhs = t.rhs(i * extra, n, &failed);
                gemm::gemm_ex(out, n, extra, &lhs(lo + hi), &rhs, dst, n, true, threads, Some(epi));
            }
        });
    }
    if failed.into_inner() {
        recycle(dst);
        return Ok(None);
    }
    Tensor::from_vec(dst, [batch, out, 2 * h, 2 * w]).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::test_support::{assert_bits_eq, assert_tensor_bits_eq};
    #[cfg(not(target_arch = "wasm32"))]
    use crate::cpu::test_support::{tensor_bits, to_f32, with_threads_no_grad};
    use crate::{Conv2dParams, no_grad, rng::Rng};

    #[test]
    fn projection_views_share_one_read_and_decline_a_busy_storage() -> Result<()> {
        let x = Tensor::from_vec(vec![1., 2., 3., 4., 5., 6.], [3, 2])?;
        let (a, b, bias) = (x.narrow(1, 0, 1)?, x.narrow(1, 1, 1)?, Tensor::zeros([3]));
        let read = || projection_inputs(&a, &b, Some(&x), &bias, &bias);
        let maps = read()?.unwrap();
        {
            let _writer = bias.cell().write();
            assert!(read()?.is_none());
        }
        x.fill_assign(0.)?;
        maps.x.read(|v| assert_eq!(v, [1., 3., 5.])).unwrap();
        maps.y.read(|v| assert_eq!(v, [2., 4., 6.])).unwrap();
        assert!(maps.tail.unwrap().read(|_| panic!("stale activation")).is_none());
        Ok(())
    }

    #[test]
    fn packing_declines_busy_and_unversioned_writes() -> Result<()> {
        let t = Tensor::from_vec((0..48).map(|x| x as f32).collect(), [3, 16])?;
        let view = t.narrow(0, 1, 2)?;
        let maps = projection_inputs(&view, &t, None, &view, &view)?.unwrap();
        let failed = AtomicBool::new(false);
        let rhs = maps.x.rhs(1, 16, &failed);
        let mut panel = [0.; 16];
        rhs.pack_panels(0, 16, 0, 1, &mut panel);
        assert_eq!(panel, std::array::from_fn(|i| (32 + i) as f32));
        assert!(!failed.load(Ordering::Relaxed));
        let version = t.storage_version();
        {
            let _writer = t.cell().write_unversioned();
            rhs.pack(0, 16, 0, 1, 16, &mut panel);
            assert!(failed.swap(false, Ordering::Relaxed));
            assert_eq!(panel, [0.; 16]);
        }
        assert_eq!(version, t.storage_version());
        rhs.pack_panels(0, 16, 0, 1, &mut panel);
        assert!(failed.into_inner());
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn three_k_blocks_preserve_the_two_internal_boundaries() -> Result<()> {
        check_projections(&[(384, 256, 0, 256), (256, 256, 64, 128)])
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn wide_projections_preserve_each_rounded_block() -> Result<()> {
        check_projections(&[(512, 256, 0, 256), (384, 384, 96, 192), (800, 640, 0, 640)])
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn partial_first_block_continues_through_the_skip() -> Result<()> {
        check_projections(&[(192, 128, 0, 128), (128, 128, 32, 64)])
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn two_images_keep_separate_prefixes_and_skip_planes() -> Result<()> {
        check_projections_for(
            2,
            &[(128, 128, 0, 64), (256, 128, 0, 128), (384, 256, 0, 256), (256, 256, 64, 128)],
        )?;
        let _guard = no_grad();
        let low = Tensor::zeros([2, 128, 8, 8]);
        let skip = Tensor::zeros([1, 128, 16, 16]);
        let bias = Tensor::zeros([64]);
        let wt = Tensor::zeros([64, 256, 1, 1]);
        assert!(try_project_upcat2x_silu(&low, &skip, None, &wt, &bias)?.is_none());
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn check_projections(shapes: &[(usize, usize, usize, usize)]) -> Result<()> {
        check_projections_for(1, shapes)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn check_projections_for(batch: usize, shapes: &[(usize, usize, usize, usize)]) -> Result<()> {
        let mut rng = Rng::seed(7113);
        for &(lo, hi, extra, out) in shapes {
            // Enough saved products for the four-worker path, even for Nano P3.
            let w = if out < 128 { 24 } else { 12 };
            let low = Tensor::randn([batch, lo, w, 8], 0., 0.35, &mut rng).transpose(2, 3)?;
            let fine = Tensor::randn([batch, hi + extra, 16, 2 * w], 0., 0.45, &mut rng);
            let skip = fine.narrow(1, 0, hi)?;
            let detail = (extra > 0).then(|| fine.narrow(1, hi, extra)).transpose()?;
            let (wt, b) = (
                Tensor::randn([out, lo + hi + extra, 1, 1], 0., 0.15, &mut rng),
                Tensor::randn([out], 0., 0.35, &mut rng),
            );
            let op = || try_project_upcat2x_silu(&low, &skip, detail.as_ref(), &wt, &b);
            assert!(op()?.is_none());
            let _guard = no_grad();
            let up = low.upsample_nearest2d(2)?;
            let parts = [&up, &skip, detail.as_ref().unwrap_or(&skip)];
            let expected = to_f32(&Tensor::conv2d_act_cat(
                &parts[..2 + usize::from(extra > 0)],
                &wt,
                Some(&b),
                &Conv2dParams::default(),
                Some(UnaryOp::Silu),
            )?);
            for threads in [1, 4] {
                let actual = with_threads_no_grad(threads, || op().unwrap().unwrap());
                assert_eq!(actual.dims(), &[batch, out, 16, 2 * w]);
                assert_bits_eq(
                    &to_f32(&actual),
                    &expected,
                    &format!("batch={batch} {lo}+{hi}+{extra}->{out} threads={threads}"),
                );
            }
            assert!(try_project_upcat2x_silu(&low, &skip, Some(&skip), &wt, &b)?.is_none());
            assert!(
                try_project_upcat2x_silu(&low, &skip, detail.as_ref(), &wt, &b.to_dtype(DType::F16)?)?
                    .is_none()
            );
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn decline_unsupported_reduction_boundaries_and_busy_storage() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        pool.install(|| {
            let _guard = no_grad();
            let low = Tensor::zeros([1, 384, 8, 8]);
            let bias = Tensor::zeros([32]);
            let skip = |hi| Tensor::zeros([1, hi, 16, 16]);
            let try_join = |hi, extra| {
                let weight = Tensor::zeros([32, 384 + hi + extra, 1, 1]);
                let detail = (extra > 0).then(|| skip(extra));
                try_project_upcat2x_silu(&low, &skip(hi), detail.as_ref(), &weight, &bias).unwrap()
            };
            assert!(try_join(64, 0).is_none()); // Skip ends inside the shared block.
            assert!(try_join(256, 64).is_none()); // Detail would share a skip block.
            assert!(try_join(gemm::MIN_SPLIT_K - 384, 0).is_none());
            assert!(try_join(256, 0).is_some());
            let narrow = low.narrow(1, 0, KC).unwrap();
            let weight = Tensor::zeros([32, KC + 128, 1, 1]);
            let fine = skip(128);
            let short = || try_project_upcat2x_silu(&narrow, &fine, None, &weight, &bias).unwrap();
            assert!(short().is_some());
            let _writer = bias.cell().write();
            assert!(try_join(256, 0).is_none());
            assert!(short().is_none());
        });
    }

    #[test]
    fn large_pools_keep_small_parallel_projections_in_one_gemm() {
        for (out, stride, lo, cin) in [(128, 16, 256, 384), (64, 8, 128, 256)] {
            let sites = |w: usize, h: usize| (w / stride) * (h / stride);
            assert!(worth_splitting(out, sites(320, 320), lo, cin, 8));
            assert!(!worth_splitting(out, sites(320, 320), lo, cin, 16));
            assert!(worth_splitting(out, sites(640, 384), lo, cin, 16));
            assert!(!worth_splitting(out, sites(640, 384), lo, cin, 28));
            assert!(worth_splitting(out, sites(640, 640), lo, cin, 28));
        }
    }

    #[test]
    fn both_prefix_positions_are_bit_exact_including_row_tails_and_strides() -> Result<()> {
        let (_guard, mut rng) = (no_grad(), Rng::seed(2316));
        for (lo, hi, out) in [(128, 128, 64), (256, 128, 128), (13, 18, 7), (24, 17, 11)] {
            let coarse = Tensor::randn([1, lo, 12, 16], 0., 0.45, &mut rng).transpose(2, 3)?;
            let fine = Tensor::randn([1, hi, 32, 24], 0., 0.45, &mut rng);
            let (weight, bias) = (
                Tensor::randn([out, lo + hi, 1, 1], 0., 0.15, &mut rng),
                Tensor::randn([out], 0., 0.25, &mut rng),
            );
            for act in [None, Some(UnaryOp::Silu), Some(UnaryOp::Sigmoid)] {
                let up = coarse.upsample_nearest2d(2)?;
                let reference = Tensor::conv2d_act_cat(
                    &[&up, &fine],
                    &weight,
                    Some(&bias),
                    &Conv2dParams::default(),
                    act,
                )?;
                let check = || -> Result<()> {
                    let _guard = no_grad();
                    let got = try_project_upcat2x(&coarse, &fine, &weight, &bias, act)?.unwrap();
                    assert_tensor_bits_eq(&got, &reference, &format!("{lo}+{hi} -> {out}, {act:?}"));
                    Ok(())
                };
                #[cfg(not(target_arch = "wasm32"))]
                for threads in [1, 4] {
                    with_threads_no_grad(threads, check)?;
                }
                #[cfg(target_arch = "wasm32")]
                check()?;
            }
        }
        Ok(())
    }

    #[test]
    fn unsupported_shapes_and_gradients_stay_on_the_original_path() -> Result<()> {
        let (low, skip) = (Tensor::zeros([1, 16, 8, 8]).requires_grad_(), Tensor::zeros([1, 8, 16, 16]));
        let (w, b) = (Tensor::zeros([7, 24, 1, 1]), Tensor::zeros([7]));
        assert!(try_project_upcat2x(&low, &skip, &w, &b, None)?.is_none());
        let _guard = no_grad();
        assert!(try_project_upcat2x(&low, &skip, &w, &b, None)?.is_some());
        assert!(
            try_project_upcat2x(&low, &skip, &Tensor::zeros([17, 24, 1, 1]), &Tensor::zeros([17]), None)?
                .is_none()
        );
        assert!(
            try_project_upcat2x(
                &low,
                &Tensor::zeros([1, 250, 16, 16]),
                &Tensor::zeros([7, 266, 1, 1]),
                &b,
                None
            )?
            .is_none()
        );
        assert!(try_project_upcat2x(&low, &low, &w, &b, None)?.is_none());
        assert!(
            try_project_upcat2x(
                &low.broadcast_to([2, 16, 8, 8])?,
                &skip.broadcast_to([2, 8, 16, 16])?,
                &w,
                &b,
                None
            )?
            .is_none()
        );
        assert!(
            try_project_upcat2x(&Tensor::zeros([1, 16, 9, 9]), &Tensor::zeros([1, 8, 18, 18]), &w, &b, None)?
                .is_none()
        );
        assert!(try_project_upcat2x(&low, &skip, &w, &b.to_dtype(DType::F16)?, None)?.is_none());
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn pyramid_is_bitwise_deterministic_across_1_4_8_28_threads() -> Result<()> {
        let mut rng = Rng::seed(8811);
        for (lo, extra, out, h, w) in [(384usize, 0usize, 256usize, 20usize, 20usize), (256, 64, 128, 40, 40)]
        {
            let coarse = Tensor::randn([1, lo, h, w], 0., 0.35, &mut rng);
            let fine = Tensor::randn([1, 256, 2 * h, 2 * w], 0., 0.45, &mut rng);
            let detail = (extra > 0).then(|| Tensor::randn([1, extra, 2 * h, 2 * w], 0., 0.3, &mut rng));
            let (wt, b) = (
                Tensor::randn([out, lo + 256 + extra, 1, 1], 0., 0.1, &mut rng),
                Tensor::randn([out], 0., 0.25, &mut rng),
            );
            let run = |threads| {
                with_threads_no_grad(threads, || {
                    tensor_bits(
                        &try_project_upcat2x_silu(&coarse, &fine, detail.as_ref(), &wt, &b)
                            .unwrap()
                            .expect("eligible"),
                    )
                })
            };
            let want = run(1);
            for threads in [4, 8, 28] {
                assert_eq!(run(threads), want, "lo={lo} extra={extra} threads={threads}");
            }
        }
        Ok(())
    }

    #[test]
    fn upsample_add2x_matches_scalar_bitwise_across_widths_and_threads() {
        let mut rng = Rng::seed(9911);
        for &(rows, w) in &[(3usize, 1usize), (7, 7), (16, 8), (19, 13), (32, 20), (512, 20)] {
            let (prefix, init): (Vec<f32>, Vec<f32>) = (
                (0..rows * w).map(|_| rng.normal()).collect(),
                (0..rows * 4 * w).map(|_| rng.normal()).collect(),
            );
            let mut want = init.clone();
            for (src, pair) in prefix.chunks_exact(w).zip(want.chunks_exact_mut(4 * w)) {
                let (a, b) = pair.split_at_mut(2 * w);
                for ((&v, l), r) in src.iter().zip(a.as_chunks_mut::<2>().0).zip(b.as_chunks_mut::<2>().0) {
                    (l[0], l[1], r[0], r[1]) = (l[0] + v, l[1] + v, r[0] + v, r[1] + v);
                }
            }
            for par in [false, true] {
                let mut got = init.clone();
                upsample_add2x(&prefix, &mut got, w, par);
                assert_bits_eq(&got, &want, &format!("rows={rows} w={w} par={par}"));
            }
        }
    }
}
