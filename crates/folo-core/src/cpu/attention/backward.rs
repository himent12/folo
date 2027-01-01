//! Gradient of attention: `dS = P * (G V^T - diag(O G^T)) * scale`, then `dQ = dS K`, `dK = dS^T Q` and
//! `dV = P^T G`, with `P = exp(Q K^T * scale - lse)` recomputed from the saved log sums.
//!
//! Neither `P` nor `dS` is ever held whole. Work goes through blocks of up to [`QUERIES`] by [`KEYS`] pairs whose
//! operands stay in L2, and all five products run on the packed GEMM micro-kernels. Queries of one head may be
//! split into parts that sum `dK` and `dV` privately. The split depends on the shapes alone and the parts are
//! added in order, so the thread count does not change the result.
//!
//! `P` and `dS` are differences of sums over the features that can be huge and still cancel. `Q K^T` therefore
//! adds its products in the order of the forward pass, and `O G^T` in that of `G V^T`: a key that takes all the
//! weight gets exactly `P = 1` and `dS = 0`.

use super::{Geometry, OP, SendPtr, has_simd, scratch_len};
use crate::backend::FlashAttnParams;
use crate::cpu::elementwise::{fast_exp, transpose_f32_2d_serial};
use crate::cpu::gemm::{NR, Operand, Strided, Sum, gemm_arows_as, madd};
use crate::cpu::reduce::col_sum_slice;
use crate::cpu::snapshot::run_reading;
use crate::cpu::{alloc_uninit, recycle, run_par};
use crate::{Result, Tensor};

/// Most queries per block: four GEMM column panels.
pub(super) const QUERIES: usize = 4 * NR;
/// Keys per block.
pub(super) const KEYS: usize = 96;
/// Parts are added until the call has this many tasks, up to [`MAX_PARTS`] per head.
const TASKS: usize = 64;
const MAX_PARTS: usize = 8;
/// Bound on the private partial sums of one call (64 MiB of floats).
const MAX_PARTIAL: usize = 1 << 24;
/// The saved log sum of queries that saw no key, which have no gradient. A finite one is valid however low it is.
const EMPTY_LSE: f32 = f32::NEG_INFINITY;

/// Queries per block. Causal blocks are smaller because their triangle goes pair by pair.
fn block_len(g: &Geometry) -> usize {
    if g.past.is_some() { QUERIES / 2 } else { QUERIES }
}

/// Queries per part of a head.
fn part_len(g: &Geometry) -> usize {
    let partial = 2 * g.heads * g.n_kv * g.d;
    let parts = (TASKS / g.heads).clamp(1, MAX_PARTS).min(1 + MAX_PARTIAL / partial);
    g.n_q.div_ceil(parts).next_multiple_of(block_len(g))
}

/// `[dQ, dK, dV]` as asked by `need`, from the forward inputs `q`, `k`, `v`, its output `o`, the output gradient
/// (laid out like `o`) and the saved log sums, all CPU `F32`.
pub(crate) fn backward(
    [q, k, v, o, grad, lse]: [&Tensor; 6],
    p: FlashAttnParams,
    need: [bool; 3],
) -> Result<[Option<Tensor>; 3]> {
    backward_impl([q, k, v, o, grad, lse], p, need, has_simd())
}

pub(super) fn backward_impl(
    [q, k, v, o, grad, lse]: [&Tensor; 6],
    p: FlashAttnParams,
    need: [bool; 3],
    simd: bool,
) -> Result<[Option<Tensor>; 3]> {
    let (g, scratch) = (Geometry::new(q, k, &p)?, scratch_len(Scratch::len(q.dims4()?.3))?);
    let shapes = [q, k, v].map(|x| x.shape().clone());
    let mut grads = std::array::from_fn(|i| alloc_uninit(if need[i] { shapes[i].numel() } else { 0 }));
    if q.numel() == 0 || k.numel() == 0 {
        grads.iter_mut().for_each(|x: &mut Vec<f32>| x.fill(0.0));
    } else {
        accumulate([q, k, v, o, grad, lse], &g, need, scratch, simd, &mut grads)?;
    }
    let mut out = [const { None }; 3];
    for (((out, data), shape), _) in out.iter_mut().zip(grads).zip(shapes).zip(need).filter(|(_, need)| *need)
    {
        *out = Some(Tensor::from_vec(data, shape)?);
    }
    Ok(out)
}

fn accumulate(
    inputs: [&Tensor; 6],
    g: &Geometry,
    need: [bool; 3],
    scratch: usize,
    simd: bool,
    grads: &mut [Vec<f32>; 3],
) -> Result<()> {
    let Geometry { heads, n_q, n_kv, d, .. } = *g;
    let (block, step, kv) = (block_len(g), part_len(g), n_kv * d);
    let parts = n_q.div_ceil(step);
    let parallel = g.parallel(heads * parts);
    // The first part of a head writes `dK` and `dV` in place, later ones to `partial[kind][head][part - 1]`.
    let later = heads * (parts - 1);
    let mut partial = [need[1], need[2]].map(|on| alloc_uninit(if on { later * kv } else { 0 }));
    let ([dq, dk, dv], [pk, pv]) = (
        grads.each_mut().map(|x| SendPtr(x.as_mut_ptr())),
        partial.each_mut().map(|x| SendPtr(x.as_mut_ptr())),
    );
    run_reading(inputs, OP, (heads * parts, 1, parallel), scratch, |[q, k, v, o, grad, lse], buf, t| {
        let (head, part) = (t / parts, t % parts);
        let queries = part * step..n_q.min((part + 1) * step);
        let row = head * n_q;
        // SAFETY: a task owns the `dQ` rows of its queries, and its head's `dK` and `dV` or one partial sum of
        // each. All of them outlive the tasks. `SendPtr`s of gradients nobody needs are never read.
        let slice = |on: bool, p: *mut f32, at: usize, len: usize| unsafe {
            if on { std::slice::from_raw_parts_mut(p.add(at), len) } else { &mut [] }
        };
        let keyed = |on: bool, first: &SendPtr<f32>, later: &SendPtr<f32>| {
            let sum = match part {
                0 => slice(on, first.ptr(), head * kv, kv),
                _ => slice(on, later.ptr(), (head * (parts - 1) + part - 1) * kv, kv),
            };
            sum.fill(0.0);
            sum
        };
        let mut out = Part {
            dq: slice(need[0], dq.ptr(), (row + queries.start) * d, queries.len() * d),
            dk: keyed(need[1], &dk, &pk),
            dv: keyed(need[2], &dv, &pv),
        };
        let head_kv = head * kv..(head + 1) * kv;
        let (k, v) = (&k[head_kv.clone()], &v[head_kv]);
        let mut scratch = Scratch::new(buf, d);
        for q0 in queries.clone().step_by(block) {
            let m = block.min(queries.end - q0);
            let tile = Tile {
                q: &q[(row + q0) * d..(row + q0 + m) * d],
                k,
                v,
                o,
                grad,
                out_at: g.out_offset(head, q0),
                out_stride: g.out_stride(),
                lse: &lse[row + q0..row + q0 + m],
                common: g.visible(q0),
                limit: g.visible(q0 + m - 1),
                d,
                scale: g.scale,
                simd,
            };
            tile.run(need, (q0 - queries.start) * d, &mut out, &mut scratch);
        }
    })?;
    if parts > 1 {
        let kinds = [(need[1], &dk, &partial[0]), (need[2], &dv, &partial[1])];
        run_par(2 * heads, parallel, |t| {
            let (head, (on, sum, partial)) = (t / 2, kinds[t % 2]);
            if on {
                // SAFETY: one task per head and kind, after every part is done.
                let sum = unsafe { std::slice::from_raw_parts_mut(sum.ptr().add(head * kv), kv) };
                let first = head * (parts - 1) * kv;
                partial[first..first + (parts - 1) * kv].chunks_exact(kv).for_each(|x| col_sum_slice(sum, x));
            }
        });
    }
    partial.into_iter().for_each(recycle);
    Ok(())
}

/// Gradients one task adds to (empty if not needed): `dQ` of its queries, and `dK` and `dV` of its head.
struct Part<'a> {
    dq: &'a mut [f32],
    dk: &'a mut [f32],
    dv: &'a mut [f32],
}

/// Buffers of one task. A feature panel holds `D` rows of sixteen queries, a query panel `m` rows of sixteen
/// features. Blocks of fewer than [`QUERIES`] queries use a prefix of each.
struct Scratch<'a> {
    q_features: &'a mut [f32],
    g_features: &'a mut [f32],
    q_panels: &'a mut [f32],
    g_panels: &'a mut [f32],
    k_panels: &'a mut [f32],
    /// `[KEYS, QUERIES]`: `Q K^T`, then `P`.
    p: &'a mut [f32],
    /// `[KEYS, QUERIES]`: `G V^T`, then `dS`.
    ds: &'a mut [f32],
    /// `[QUERIES, KEYS]`: `dS` transposed.
    ds_rows: &'a mut [f32],
}

impl<'a> Scratch<'a> {
    fn lens(d: usize) -> Option<[usize; 8]> {
        let (panels, block) = (d.checked_next_multiple_of(NR)?, KEYS * QUERIES);
        let (queries, keys) = (panels.checked_mul(QUERIES)?, panels.checked_mul(KEYS)?);
        Some([queries, queries, queries, queries, keys, block, block, block])
    }

    /// Floats a task needs for width `d`, unless that overflows.
    fn len(d: usize) -> Option<usize> {
        Self::lens(d)?.into_iter().try_fold(0, usize::checked_add)
    }

    fn new(mut buf: &'a mut [f32], d: usize) -> Self {
        let [q_features, g_features, q_panels, g_panels, k_panels, p, ds, ds_rows] = Self::lens(d)
            .expect("checked by `len`")
            .map(|len| buf.split_off_mut(..len).expect("scratch holds every buffer"));
        Self { q_features, g_features, q_panels, g_panels, k_panels, p, ds, ds_rows }
    }
}

/// Up to [`QUERIES`] queries of one head.
struct Tile<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    o: &'a [f32],
    grad: &'a [f32],
    /// Row of the first query in `o` and `grad`, and the distance between rows.
    out_at: usize,
    out_stride: usize,
    lse: &'a [f32],
    /// Keys visible to query 0 and to the last query. Query `j` sees `common + j` if any is hidden from query 0.
    common: usize,
    limit: usize,
    d: usize,
    scale: f32,
    simd: bool,
}

/// Pointers to `KEYS` rows `stride` floats apart, repeating the last of the `n` that exist.
fn rows(x: &[f32], stride: usize, width: usize, n: usize) -> [*const f32; KEYS] {
    const { assert!(KEYS >= QUERIES) };
    std::array::from_fn(|i| x[i.min(n - 1) * stride..][..width].as_ptr())
}

impl Tile<'_> {
    /// Row of query `j` in `x`, which is laid out like the output.
    fn out_row<'a>(&self, x: &'a [f32], j: usize) -> &'a [f32] {
        &x[self.out_at + j * self.out_stride..][..self.d]
    }

    /// `dq` is where the rows of this tile start in `out.dq`.
    fn run(&self, [need_q, need_k, need_v]: [bool; 3], dq: usize, out: &mut Part<'_>, s: &mut Scratch<'_>) {
        let (&Self { q, k, v, o, grad, lse, common, limit, d, .. }, m) = (self, self.lse.len());
        let need_s = need_q || need_k;
        let empty = |j: usize| lse[j] == EMPTY_LSE;
        let any_empty = (0..m).any(empty);

        let (mut log_sum, mut mean) = ([0.0f32; QUERIES], [0.0f32; QUERIES]);
        log_sum[..m].copy_from_slice(lse);
        Strided::rhs(q, 0, 1, d).pack_panels(0, m, 0, d, s.q_features);
        if need_s {
            // The key panels are free until the first block of keys.
            Strided::rhs(o, self.out_at, 1, self.out_stride).pack_panels(0, m, 0, d, s.k_panels);
            Strided::rhs(grad, self.out_at, 1, self.out_stride).pack_panels(0, m, 0, d, s.g_features);
            let lanes = m.next_multiple_of(NR);
            column_dots(
                &s.k_panels[..lanes * d],
                &s.g_features[..lanes * d],
                d,
                &mut mean[..lanes],
                self.simd,
            );
        }
        for (need, x, at, stride, panels) in [
            (need_k, q, 0, d, &mut *s.q_panels),
            (need_v, grad, self.out_at, self.out_stride, &mut *s.g_panels),
        ] {
            if need {
                Strided::rhs(x, at, stride, 1).pack_panels(0, d, 0, m, panels);
                for j in (0..m).filter(|&j| any_empty && empty(j)) {
                    panels.chunks_exact_mut(m * NR).for_each(|panel| panel[j * NR..][..NR].fill(0.0));
                }
            }
        }

        for k0 in (0..limit).step_by(KEYS) {
            let keys = KEYS.min(limit - k0);
            // Every query sees the first `shared` keys of the block.
            let shared = common.saturating_sub(k0).min(keys);
            let products = |keys_of: &[f32], features: &[f32], out: &mut [f32]| {
                let (rows, lanes) = (rows(&keys_of[k0 * d..], d, d, keys), m.next_multiple_of(NR));
                gemm_arows_as(
                    keys,
                    lanes,
                    d,
                    &rows,
                    0,
                    features,
                    d * NR,
                    out,
                    QUERIES,
                    Sum::InOrder,
                    self.simd,
                );
            };
            products(k, s.q_features, s.p);
            if need_s {
                products(v, s.g_features, s.ds);
            }
            let lanes = m.next_multiple_of(8);
            let (p, ds) = (s.p.as_chunks_mut::<QUERIES>().0, s.ds.as_chunks_mut::<QUERIES>().0);
            for (p, ds) in p.iter_mut().zip(ds).take(keys) {
                let (p, ds) = (&mut p[..lanes], &mut ds[..if need_s { lanes } else { 0 }]);
                weigh(p, ds, &log_sum, &mean, self.scale, self.simd);
                if any_empty {
                    for j in (0..m).filter(|&j| empty(j)) {
                        p[j] = 0.0;
                        ds.get_mut(j).into_iter().for_each(|ds| *ds = 0.0);
                    }
                }
            }
            if shared > 0 {
                if need_q {
                    transpose_f32_2d_serial(s.ds, QUERIES, s.ds_rows, KEYS, shared, m);
                    Strided::rhs(k, k0 * d, d, 1).pack_panels(0, d, 0, shared, s.k_panels);
                    let ds = rows(s.ds_rows, KEYS, shared, m);
                    let dq = &mut out.dq[dq..dq + m * d];
                    let sum = if k0 > 0 { Sum::Add } else { Sum::Set };
                    gemm_arows_as(m, d, shared, &ds, 0, s.k_panels, shared * NR, dq, d, sum, self.simd);
                }
                let add = |weights: &[f32], panels: &[f32], sum: &mut [f32]| {
                    let weights = rows(weights, QUERIES, m, shared);
                    let sum = &mut sum[k0 * d..];
                    gemm_arows_as(shared, d, m, &weights, 0, panels, m * NR, sum, d, Sum::Add, self.simd);
                };
                if need_k {
                    add(s.ds, s.q_panels, out.dk);
                }
                if need_v {
                    add(s.p, s.g_panels, out.dv);
                }
            }
            // Only pairs the mask allows may be multiplied: `0 * inf` would leak a NaN.
            for i in shared..keys {
                let (key, first) = ((k0 + i) * d, k0 + i + 1 - common);
                for j in (first..m).filter(|&j| !(any_empty && empty(j))) {
                    let (p, ds) = (s.p[i * QUERIES + j], s.ds[i * QUERIES + j]);
                    if need_q {
                        axpy(&mut out.dq[dq + j * d..][..d], &k[key..key + d], ds, self.simd);
                    }
                    if need_k {
                        axpy(&mut out.dk[key..key + d], &q[j * d..][..d], ds, self.simd);
                    }
                    if need_v {
                        axpy(&mut out.dv[key..key + d], self.out_row(grad, j), p, self.simd);
                    }
                }
            }
        }
        for j in (0..m).filter(|&j| need_q && any_empty && empty(j)) {
            out.dq[dq + j * d..][..d].fill(0.0);
        }
    }
}

/// Dot products of the columns of `x` and `y`, both in panels of `d` rows by [`NR`] columns. Products are added in
/// order of the row, fused if `simd` and else by [`madd`], which is what [`Sum::InOrder`] does.
fn column_dots(x: &[f32], y: &[f32], d: usize, out: &mut [f32], simd: bool) {
    #[inline(always)]
    fn go(x: &[f32], y: &[f32], d: usize, out: &mut [f32], add: impl Fn(f32, f32, f32) -> f32) {
        let panels = x.chunks_exact(d * NR).zip(y.chunks_exact(d * NR));
        for (out, (x, y)) in out.as_chunks_mut::<NR>().0.iter_mut().zip(panels) {
            let mut acc = [0.0f32; NR];
            for (x, y) in x.as_chunks::<NR>().0.iter().zip(y.as_chunks::<NR>().0) {
                for (acc, (&x, &y)) in acc.iter_mut().zip(x.iter().zip(y)) {
                    *acc = add(*acc, x, y);
                }
            }
            *out = acc;
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn fused(x: &[f32], y: &[f32], d: usize, out: &mut [f32]) {
        go(x, y, d, out, |acc, x, y| x.mul_add(y, acc));
    }
    assert!(out.len().is_multiple_of(NR) && x.len() == out.len() * d && y.len() == x.len());
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: `simd` implies AVX2+FMA.
        unsafe { fused(x, y, d, out) };
        return;
    }
    debug_assert!(!simd);
    go(x, y, d, out, |acc, x, y| madd(x, y, acc));
}

/// `p = exp(p * scale - log_sum)`, then `ds = p * (ds - mean) * scale` unless `ds` is empty. Lengths are multiples
/// of eight. A probability never exceeds 1, though the rounded exponent of a dominant key can exceed 0.
fn weigh(
    p: &mut [f32],
    ds: &mut [f32],
    log_sum: &[f32; QUERIES],
    mean: &[f32; QUERIES],
    scale: f32,
    simd: bool,
) {
    assert!(p.len() <= QUERIES && p.len().is_multiple_of(8) && (ds.is_empty() || ds.len() == p.len()));
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: `simd` implies AVX2+FMA, and the lengths were asserted above.
        unsafe { weigh_avx2(p, ds, log_sum, mean, scale) };
        return;
    }
    debug_assert!(!simd);
    for (p, &l) in p.iter_mut().zip(log_sum) {
        let x = *p * scale - l;
        *p = fast_exp(if x > 0.0 { 0.0 } else { x });
    }
    for ((ds, &p), &mean) in ds.iter_mut().zip(&*p).zip(mean) {
        *ds = p * (*ds - mean) * scale;
    }
}

/// # Safety
/// `p.len()` must be a multiple of eight up to [`QUERIES`], and `ds` empty or as long.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn weigh_avx2(
    p: &mut [f32],
    ds: &mut [f32],
    log_sum: &[f32; QUERIES],
    mean: &[f32; QUERIES],
    scale: f32,
) {
    use std::arch::x86_64::*;
    let vscale = _mm256_set1_ps(scale);
    for i in (0..p.len()).step_by(8) {
        // SAFETY: `i + 8 <= p.len() <= QUERIES`, and `ds` is as long as `p` if it is not empty.
        unsafe {
            let at = p.as_mut_ptr().add(i);
            // Round the scaled score first, as the forward pass did, so that a dominant key cancels exactly
            // however large its score is. A fused subtraction would leave the rounding error in the exponent.
            let score = _mm256_mul_ps(_mm256_loadu_ps(at), vscale);
            let x = _mm256_sub_ps(score, _mm256_loadu_ps(log_sum.as_ptr().add(i)));
            // The second operand of `min` survives if either is NaN.
            let e = super::avx2::exp8(_mm256_min_ps(_mm256_setzero_ps(), x));
            _mm256_storeu_ps(at, e);
            if !ds.is_empty() {
                let at = ds.as_mut_ptr().add(i);
                let centred = _mm256_sub_ps(_mm256_loadu_ps(at), _mm256_loadu_ps(mean.as_ptr().add(i)));
                _mm256_storeu_ps(at, _mm256_mul_ps(_mm256_mul_ps(e, centred), vscale));
            }
        }
    }
}

/// `y += a * x`, with the same bits in both versions.
fn axpy(y: &mut [f32], x: &[f32], a: f32, simd: bool) {
    #[inline(always)]
    fn go(y: &mut [f32], x: &[f32], a: f32) {
        y.iter_mut().zip(x).for_each(|(y, &x)| *y += a * x);
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn wide(y: &mut [f32], x: &[f32], a: f32) {
        go(y, x, a);
    }
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: `simd` implies AVX2.
        unsafe { wide(y, x, a) };
        return;
    }
    debug_assert!(!simd);
    go(y, x, a);
}
