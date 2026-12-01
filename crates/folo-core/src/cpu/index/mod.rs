//! Index-based kernels on contiguous data viewed as `[outer, d, inner]`.
//!
//! The accumulating kernels (`index_add`, `scatter_add` and the gradients of `index_select` / `gather`) add the
//! source entries that land on one destination element in increasing source order whatever the thread count,
//! so their results are bitwise identical to a serial loop: rows are partitioned between tasks by destination,
//! never split between them.

mod simd;
#[cfg(test)]
mod tests;

#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use super::elementwise::SendPtr;
use super::reduce::col_sum_slice;
use super::{CHUNK, PAR_MIN, alloc_uninit, par_chunks, par_for};
use crate::{Error, Result};

#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[inline]
fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

/// Scalar fallback for index validation and conversion to `usize`.
fn to_usize_scalar<I: Copy + Into<i64>>(op: &'static str, idx: &[I], size: usize) -> Result<Vec<usize>> {
    idx.iter()
        .map(|&i| {
            let v: i64 = i.into();
            if v < 0 || v as u64 >= size as u64 {
                Err(Error::IndexOutOfRange { op, index: v, size })
            } else {
                Ok(v as usize)
            }
        })
        .collect()
}

macro_rules! def_to_usize {
    ($name:ident, $ty:ty, $avx_ok:expr, $avx_call:expr, $wasm_call:expr) => {
        pub(crate) fn $name(op: &'static str, idx: &[$ty], size: usize) -> Result<Vec<usize>> {
            if idx.is_empty() {
                return Ok(Vec::new());
            }
            if size == 0 {
                return Err(Error::IndexOutOfRange { op, index: idx[0].into(), size: 0 });
            }
            #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
            if ($avx_ok)(size) && has_avx2() {
                let mut out = vec![0usize; idx.len()];
                let run = |s: &[$ty], d: &mut [usize]| ($avx_call)(s, d, size);
                if idx.len() >= PAR_MIN {
                    let first_bad = AtomicUsize::new(usize::MAX);
                    par_chunks(&mut out, CHUNK, &|c, chunk| {
                        let start = c * CHUNK;
                        if start < first_bad.load(Ordering::Relaxed)
                            && let Some(off) = run(&idx[start..start + chunk.len()], chunk)
                        {
                            first_bad.fetch_min(start + off, Ordering::Relaxed);
                        }
                    });
                    let bad = first_bad.load(Ordering::Relaxed);
                    return if bad != usize::MAX {
                        Err(Error::IndexOutOfRange { op, index: idx[bad].into(), size })
                    } else {
                        Ok(out)
                    };
                }
                return match run(idx, &mut out) {
                    Some(bad) => Err(Error::IndexOutOfRange { op, index: idx[bad].into(), size }),
                    None => Ok(out),
                };
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if idx.len() >= 4 {
                let mut out = vec![0usize; idx.len()];
                return match ($wasm_call)(idx, &mut out, size) {
                    Some(bad) => Err(Error::IndexOutOfRange { op, index: idx[bad].into(), size }),
                    None => Ok(out),
                };
            }
            to_usize_scalar(op, idx, size)
        }
    };
}

def_to_usize!(
    to_usize_i64,
    i64,
    |size: usize| size <= i64::MAX as usize,
    |s, d, size: usize| unsafe { simd::to_usize_i64_chunk_avx2(s, d, (size - 1) as i64) },
    |s, d, size: usize| simd::to_usize_i64_chunk_wasm(s, d, (size - 1) as i64)
);
def_to_usize!(
    to_usize_u32,
    u32,
    |_: usize| true,
    |s, d, size: usize| unsafe { simd::to_usize_u32_chunk_avx2(s, d, size) },
    |s, d, size: usize| simd::to_usize_u32_chunk_wasm(s, d, size)
);

#[inline]
fn gather_1d_slice(src: &[f32], ix: &[usize], dst: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    if ix.len() >= 8 && src.len() <= i32::MAX as usize && has_avx2() {
        // SAFETY: AVX2 was detected and `src.len() <= i32::MAX`.
        unsafe { simd::gather_1d_f32_avx2(src, ix, dst) };
        return;
    }
    dst.iter_mut().zip(ix).for_each(|(v, &j)| *v = src[j]);
}

#[inline]
fn gather_row_slice(src_block: &[f32], inner: usize, k0: usize, ix: &[usize], dst: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    if ix.len() >= 8 && src_block.len() <= i32::MAX as usize && has_avx2() {
        // SAFETY: AVX2 was detected and `src_block.len() <= i32::MAX`.
        unsafe { simd::gather_row_f32_avx2(src_block, inner, k0, ix, dst) };
        return;
    }
    for (q, (v, &j)) in dst.iter_mut().zip(ix).enumerate() {
        *v = src_block[j * inner + k0 + q];
    }
}

/// Dispatch `[rows, row_len]` output writes by chunked rows (parallel above `PAR_MIN`).
fn par_row_chunks<T: Send>(out: &mut [T], row_len: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let run = |r0: usize, chunk: &mut [T]| {
        for (off, dst) in chunk.chunks_exact_mut(row_len).enumerate() {
            f(r0 + off, dst);
        }
    };
    if out.len() >= PAR_MIN {
        let rows_per = (CHUNK / row_len).max(1);
        par_chunks(out, rows_per * row_len, &|c, chunk| run(c * rows_per, chunk));
    } else {
        run(0, out);
    }
}

/// Dispatch `[rows, row_len]` output writes: row-chunked when `rows >= threads`, else tiled along `row_len`.
fn par_2d_tiles(
    out: &mut [f32],
    rows: usize,
    row_len: usize,
    run_tile: impl Fn(usize, usize, &mut [f32]) + Sync,
) {
    if out.len() < PAR_MIN || rows >= rayon::current_num_threads() {
        par_row_chunks(out, row_len, |r, dst| run_tile(r, 0, dst));
        return;
    }
    let step = CHUNK.min(row_len).max(1);
    let tiles = row_len.div_ceil(step);
    let optr = SendPtr(out.as_mut_ptr());
    let optr = &optr;
    par_for(rows * tiles, &|t| {
        let (r, k0) = (t / tiles, (t % tiles) * step);
        let len = (row_len - k0).min(step);
        // SAFETY: each `(r, k0..k0 + len)` owns a disjoint slice in `out`.
        let dst = unsafe { std::slice::from_raw_parts_mut(optr.0.add(r * row_len + k0), len) };
        run_tile(r, k0, dst);
    });
}

/// `out[o, i, :] = x[o, idx[i], :]` for `f32`, using pooled uninitialized storage and AVX2 gather for `inner == 1`.
pub(crate) fn index_select_f32(
    x: &[f32],
    (outer, d, inner): (usize, usize, usize),
    idx: &[usize],
) -> Vec<f32> {
    let n = idx.len();
    let mut out = alloc_uninit(outer * n * inner);
    if out.is_empty() {
        return out;
    }
    if inner == 1 {
        par_2d_tiles(&mut out, outer, n, |o, i0, dst| {
            gather_1d_slice(&x[o * d..(o + 1) * d], &idx[i0..i0 + dst.len()], dst);
        });
    } else {
        par_row_chunks(&mut out, inner, |r, dst| {
            let s = ((r / n) * d + idx[r % n]) * inner;
            dst.copy_from_slice(&x[s..s + inner]);
        });
    }
    out
}

/// `out[o, i, :] = x[o, idx[i], :]`.
pub(crate) fn index_select<T: Copy + Send + Sync + Default>(
    x: &[T],
    (outer, d, inner): (usize, usize, usize),
    idx: &[usize],
) -> Vec<T> {
    let n = idx.len();
    let mut out = vec![T::default(); outer * n * inner];
    if !out.is_empty() {
        par_row_chunks(&mut out, inner, |r, dst| {
            let s = ((r / n) * d + idx[r % n]) * inner;
            dst.copy_from_slice(&x[s..s + inner]);
        });
    }
    out
}

/// Group `0..n` by `key(i) < num_keys` in strictly increasing source order per key (stable).
fn group_by_dest(
    n: usize,
    num_keys: usize,
    key: impl Fn(usize) -> usize,
) -> (Vec<usize>, Vec<(usize, std::ops::Range<usize>)>) {
    if num_keys <= n.saturating_mul(4).max(65_536) {
        let mut cursor = vec![0usize; num_keys];
        (0..n).for_each(|i| cursor[key(i)] += 1);
        let (mut runs, mut pos) = (Vec::new(), 0usize);
        for (j, slot) in cursor.iter_mut().enumerate() {
            let c = *slot;
            if c > 0 {
                *slot = pos;
                runs.push((j, pos..pos + c));
                pos += c;
            }
        }
        let mut order = vec![0usize; n];
        for i in 0..n {
            let j = key(i);
            order[cursor[j]] = i;
            cursor[j] += 1;
        }
        return (order, runs);
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| key(i));
    let mut runs: Vec<(usize, std::ops::Range<usize>)> = Vec::new();
    for (p, &i) in order.iter().enumerate() {
        let k = key(i);
        match runs.last_mut() {
            Some((j, r)) if *j == k => r.end = p + 1,
            _ => runs.push((k, p..p + 1)),
        }
    }
    (order, runs)
}

/// `out[o, idx[i], :] += src[o, i, :]` in place.
pub(crate) fn index_add_into(
    out: &mut [f32],
    (outer, d, inner): (usize, usize, usize),
    idx: &[usize],
    src: &[f32],
) {
    let n = idx.len();
    if out.is_empty() || n == 0 || inner == 0 {
        return;
    }
    let add = |dst: &mut [f32], o: usize, i: usize| {
        col_sum_slice(dst, &src[(o * n + i) * inner..(o * n + i + 1) * inner])
    };
    if outer * n * inner < PAR_MIN {
        for (o, block) in out.chunks_mut(d * inner).enumerate() {
            for (i, &j) in idx.iter().enumerate() {
                add(&mut block[j * inner..(j + 1) * inner], o, i);
            }
        }
        return;
    }
    let (order, runs) = group_by_dest(n, d, |i| idx[i]);
    let mut tasks = Vec::with_capacity(outer * runs.len());
    for (o, block) in out.chunks_mut(d * inner).enumerate() {
        let (mut rest, mut at) = (block, 0);
        for (j, r) in &runs {
            let (_, tail) = rest.split_at_mut((j - at) * inner);
            let (row, tail) = tail.split_at_mut(inner);
            tasks.push((row, o, r.clone()));
            (rest, at) = (tail, j + 1);
        }
    }
    let per_task = (n * inner / runs.len()).max(1);
    tasks.into_par_iter().with_min_len((CHUNK / per_task).max(1)).for_each(|(row, o, r)| {
        order[r].iter().for_each(|&i| add(row, o, i));
    });
}

fn copy_then_acc(x: &[f32], f: impl FnOnce(&mut [f32])) -> Vec<f32> {
    let mut out = alloc_uninit(x.len());
    if out.len() >= PAR_MIN {
        out.par_chunks_mut(CHUNK).zip(x.par_chunks(CHUNK)).for_each(|(d, s)| d.copy_from_slice(s));
    } else {
        out.copy_from_slice(x);
    }
    f(&mut out);
    out
}

/// `out = x; out[o, idx[i], :] += src[o, i, :]`.
pub(crate) fn index_add(x: &[f32], s3: (usize, usize, usize), idx: &[usize], src: &[f32]) -> Vec<f32> {
    copy_then_acc(x, |out| index_add_into(out, s3, idx, src))
}

/// `out[o, i, j] = x[o, idx[o, i, j], j]` for `f32`, division-free with pooled storage and AVX2 gather.
pub(crate) fn gather_f32(
    x: &[f32],
    (outer, d, inner): (usize, usize, usize),
    idx: &[usize],
    di: usize,
) -> Vec<f32> {
    let mut out = alloc_uninit(idx.len());
    if out.is_empty() {
        return out;
    }
    if inner == 1 {
        if di == 1 {
            let run_chunk = |c: usize, dst: &mut [f32]| {
                let (o0, len) = (c * CHUNK, dst.len());
                for (t, (v, &j)) in dst.iter_mut().zip(&idx[o0..o0 + len]).enumerate() {
                    *v = x[(o0 + t) * d + j];
                }
            };
            if out.len() >= PAR_MIN {
                par_chunks(&mut out, CHUNK, &run_chunk);
            } else {
                run_chunk(0, &mut out);
            }
        } else {
            par_2d_tiles(&mut out, outer, di, |o, i0, dst| {
                gather_1d_slice(&x[o * d..(o + 1) * d], &idx[o * di + i0..o * di + i0 + dst.len()], dst);
            });
        }
        return out;
    }
    let block_len = d * inner;
    par_2d_tiles(&mut out, outer * di, inner, |r, k0, dst| {
        let o = r / di;
        gather_row_slice(
            &x[o * block_len..(o + 1) * block_len],
            inner,
            k0,
            &idx[r * inner + k0..r * inner + k0 + dst.len()],
            dst,
        );
    });
    out
}

/// `out[o, i, j] = x[o, idx[o, i, j], j]`, with `idx` of shape `[outer, di, inner]`.
pub(crate) fn gather<T: Copy + Send + Sync + Default>(
    x: &[T],
    (_outer, d, inner): (usize, usize, usize),
    idx: &[usize],
    di: usize,
) -> Vec<T> {
    let mut out = vec![T::default(); idx.len()];
    if !out.is_empty() {
        let block_len = d * inner;
        par_row_chunks(&mut out, inner, |r, dst| {
            let o = r / di;
            let src_block = &x[o * block_len..(o + 1) * block_len];
            for (k, (v, &j)) in dst.iter_mut().zip(&idx[r * inner..(r + 1) * inner]).enumerate() {
                *v = src_block[j * inner + k];
            }
        });
    }
    out
}

/// `out[o, idx[o, i, j], j] += src[o, i, j]` in place, with `idx`/`src` of shape `[outer, di, inner]`.
pub(crate) fn scatter_add_into(
    out: &mut [f32],
    (outer, d, inner): (usize, usize, usize),
    idx: &[usize],
    src: &[f32],
    di: usize,
) {
    if out.is_empty() || idx.is_empty() {
        return;
    }
    let block_len = d * inner;
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    let can_avx2 = inner >= 8 && block_len <= i32::MAX as usize && has_avx2();
    let scatter_row = |blk_ptr: *mut f32, c0: usize, row_ix: &[usize], row_s: &[f32]| {
        #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
        if can_avx2 && row_s.len() >= 8 {
            // SAFETY: caller guarantees exclusive ownership of `c0..c0 + row_s.len()` and valid indices `< d`.
            unsafe { simd::scatter_add_cols_avx2(blk_ptr, inner, c0, row_ix, row_s) };
            return;
        }
        for (t, (&v, &j)) in row_s.iter().zip(row_ix).enumerate() {
            // SAFETY: `j < d` and `c0 + t < inner`, exclusively owned by caller.
            unsafe { *blk_ptr.add(j * inner + c0 + t) += v };
        }
    };
    let block = |(o, dst): (usize, &mut [f32])| {
        let (s, ix) =
            (&src[o * di * inner..(o + 1) * di * inner], &idx[o * di * inner..(o + 1) * di * inner]);
        if inner == 1 {
            s.iter().zip(ix).for_each(|(&v, &j)| dst[j] += v);
        } else {
            for i in 0..di {
                scatter_row(
                    dst.as_mut_ptr(),
                    0,
                    &ix[i * inner..(i + 1) * inner],
                    &s[i * inner..(i + 1) * inner],
                );
            }
        }
    };
    if outer * di * inner < PAR_MIN {
        out.chunks_mut(block_len).enumerate().for_each(block);
    } else if outer >= rayon::current_num_threads() {
        par_chunks(out, block_len, &|i, c| block((i, c)));
    } else if inner >= 64 {
        let (base, cols) = (SendPtr(out.as_mut_ptr()), (CHUNK / di).clamp(16, inner));
        let per = inner.div_ceil(cols);
        par_for(outer * per, &|t| {
            let p = &base;
            let (o, c0) = (t / per, (t % per) * cols);
            let c1 = (c0 + cols).min(inner);
            // SAFETY: this task exclusively owns columns `c0..c1` of block `o`.
            let blk_ptr = unsafe { p.0.add(o * block_len) };
            for i in 0..di {
                let r = (o * di + i) * inner;
                scatter_row(blk_ptr, c0, &idx[r + c0..r + c1], &src[r + c0..r + c1]);
            }
        });
    } else {
        for o in 0..outer {
            let blk = &mut out[o * block_len..(o + 1) * block_len];
            let (ix, s) =
                (&idx[o * di * inner..(o + 1) * di * inner], &src[o * di * inner..(o + 1) * di * inner]);
            let (order, runs) = if inner == 1 {
                group_by_dest(ix.len(), d, |e| ix[e])
            } else {
                group_by_dest(ix.len(), block_len, |e| ix[e] * inner + e % inner)
            };
            let base = SendPtr(blk.as_mut_ptr());
            runs.par_iter().with_min_len(CHUNK / 8).for_each(|(t, r)| {
                let p = &base;
                // SAFETY: `t < d * inner` and every destination is a distinct run, owned by one task.
                let dst = unsafe { &mut *p.0.add(*t) };
                *dst = order[r.clone()].iter().fold(*dst, |acc, &e| acc + s[e]);
            });
        }
    }
}

/// `out = x; out[o, idx[o, i, j], j] += src[o, i, j]`.
pub(crate) fn scatter_add(
    x: &[f32],
    s3: (usize, usize, usize),
    idx: &[usize],
    src: &[f32],
    di: usize,
) -> Vec<f32> {
    copy_then_acc(x, |out| scatter_add_into(out, s3, idx, src, di))
}
