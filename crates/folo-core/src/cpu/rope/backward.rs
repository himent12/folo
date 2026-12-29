//! Fused, deterministic, lock-safe CPU backward driver for [`Tensor::qkv_qk_norm_rope2d`].
//!
//! All operands (activations, incoming gradients, saved `rstd`, weights, and RoPE tables — `F32` or `F16`)
//! are gathered under one deduplicated storage read guard, including on concurrent-writer retry. Weight
//! gradients accumulate into a fixed `(b, n, h, hd)`-only block partition reduced by pairwise binary tree so
//! outputs are bitwise reproducible across every Rayon thread count.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use smallvec::SmallVec;

use crate::cpu::elementwise::SendPtr;
use crate::cpu::reduce::{col_sum_slice, tree_combine};
use crate::cpu::{CHUNK, PAR_MIN, PooledSlice, alloc_uninit, alloc_zeroed, f32s, recycle, run_par};
use crate::ops::try_with_views_dyn;
use crate::{CpuStorage, Result, Shape, Storage, Tensor};

use super::kernels::{QkvKernelCfg, RopeTables, qkv_bwd_block};
use super::{
    FlatBuf, ParInput, ParPrealloc, QkvCpuParams, SerialPrep, TableLayout, cast_dt, checked_f32_len,
    gather_float_into, with_views_deadlock_free,
};

fn tree_sum_vecs(parts: Vec<Vec<f32>>) -> Vec<f32> {
    tree_combine(parts, |mut a, b| {
        col_sum_slice(&mut a, &b);
        recycle(b);
        a
    })
    .unwrap_or_default()
}

/// Fused, deterministic, lock-safe CPU backward for [`Tensor::qkv_qk_norm_rope2d`].
pub(crate) fn qkv_qk_norm_rope2d_bwd_cpu(
    qkv: &Tensor,
    p: &QkvCpuParams<'_>,
    grads_in: [Option<&Tensor>; 3],
    rstd_qk: Option<&Tensor>,
    need: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    const OP: &str = "qkv_qk_norm_rope2d_backward";
    let (b, n, h, hd) = (p.b, p.n, p.h, p.hd);
    let dt = qkv.dtype();
    if !need.iter().any(|&v| v) {
        return Ok((None, None, None));
    }

    let d = checked_f32_len(&[h, hd], OP, qkv.shape())?;
    let three_d = checked_f32_len(&[3, d], OP, qkv.shape())?;
    let total_tokens = checked_f32_len(&[b, n], OP, qkv.shape())?;
    let qkv_elems = checked_f32_len(&[total_tokens, three_d], OP, qkv.shape())?;
    let m = checked_f32_len(&[b, h, n], OP, qkv.shape())?;
    let total_elems = checked_f32_len(&[m, hd], OP, qkv.shape())?;
    if qkv_elems == 0 {
        return Ok((
            need[0].then(|| qkv.zeros_like()).transpose()?,
            (need[1] && p.w_q.is_some()).then(|| p.w_q.unwrap().zeros_like()).transpose()?,
            (need[2] && p.w_k.is_some()).then(|| p.w_k.unwrap().zeros_like()).transpose()?,
        ));
    }

    let need_dqkv = need[0];
    let need_dwq = need[1] && p.qk_norm && p.w_q.is_some() && grads_in[0].is_some();
    let need_dwk = need[2] && p.qk_norm && p.w_k.is_some() && grads_in[1].is_some();
    if !need_dqkv && !need_dwq && !need_dwk {
        return Ok((None, None, None));
    }
    let use_g = [need_dqkv || need_dwq, need_dqkv || need_dwk, need_dqkv];
    let need_rstd = p.qk_norm && ((use_g[0] && grads_in[0].is_some()) || (use_g[1] && grads_in[1].is_some()));
    let rstd_t = need_rstd.then(|| rstd_qk.expect("rstd_qk"));
    let rstd_elems = if need_rstd { checked_f32_len(&[2, m], OP, rstd_t.unwrap().shape())? } else { 0 };

    // Assemble EVERY needed operand (qkv, grads, rstd, weights, RoPE tables) into ONE deduplicated lock list.
    let mut ts: SmallVec<[&Tensor; 11]> = smallvec::smallvec![qkv];
    let mut primary_lens: SmallVec<[usize; 5]> = smallvec::smallvec![qkv_elems];
    let g_idx: [Option<usize>; 3] = std::array::from_fn(|k| {
        if use_g[k] {
            grads_in[k].map(|t| {
                let i = ts.len();
                ts.push(t);
                primary_lens.push(total_elems);
                i
            })
        } else {
            None
        }
    });
    let r_idx = rstd_t.map(|t| {
        let i = ts.len();
        ts.push(t);
        primary_lens.push(rstd_elems);
        i
    });
    let n_primary = ts.len();
    let tlayout = TableLayout::append(p, &mut ts, OP)?;

    // Fixed thread-count-independent block partition for bitwise reproducibility across thread counts.
    let n_blocks = if total_elems >= PAR_MIN && total_tokens > 1 {
        let approx = (total_elems / CHUNK).clamp(1, 64).min(total_tokens);
        let toks_per = total_tokens.div_ceil(approx).max(1);
        total_tokens.div_ceil(toks_per)
    } else {
        1
    };
    let toks_per_block = total_tokens.div_ceil(n_blocks);
    let parallel = cfg!(not(target_arch = "wasm32"))
        && n_blocks > 1
        && total_elems >= PAR_MIN
        && rayon::current_num_threads() > 1;
    let need_gp_scratch = p.rope2d.is_some() && p.qk_norm && hd > 256;

    // Allocate all outputs and any large-head scratch BEFORE acquiring any storage read guard.
    let mut dqkv_vec = if need_dqkv { alloc_uninit(qkv_elems) } else { Vec::new() };
    let mut dwq_parts: Vec<Vec<f32>> =
        if need_dwq { (0..n_blocks).map(|_| alloc_zeroed(hd)).collect() } else { Vec::new() };
    let mut dwk_parts: Vec<Vec<f32>> =
        if need_dwk { (0..n_blocks).map(|_| alloc_zeroed(hd)).collect() } else { Vec::new() };
    let mut serial_gp = if need_gp_scratch { vec![0.0f32; hd] } else { Vec::new() };

    let run_serial = |qkv_s: &[f32],
                      gs: [Option<&[f32]>; 3],
                      rstd_s: Option<&[f32]>,
                      cfg: &QkvKernelCfg<'_>,
                      dqkv_out: &mut [f32],
                      dwq_ps: &mut [Vec<f32>],
                      dwk_ps: &mut [Vec<f32>],
                      gp_buf: &mut [f32]| {
        for blk in 0..n_blocks {
            let tok0 = blk * toks_per_block;
            let tok1 = (tok0 + toks_per_block).min(total_tokens);
            let dqkv_blk = need_dqkv.then(|| &mut dqkv_out[tok0 * three_d..tok1 * three_d]);
            let dwq_blk = dwq_ps.get_mut(blk).map(|v| {
                v.fill(0.0);
                v.as_mut_slice()
            });
            let dwk_blk = dwk_ps.get_mut(blk).map(|v| {
                v.fill(0.0);
                v.as_mut_slice()
            });
            qkv_bwd_block(
                qkv_s, gs, rstd_s, cfg, dqkv_blk, dwq_blk, dwk_blk, gp_buf, tok0, tok1, b, n, h, hd,
            );
        }
    };

    if !parallel {
        let mut all_lens: SmallVec<[usize; 11]> = primary_lens.iter().copied().collect();
        if tlayout.wq.is_some() {
            all_lens.push(hd);
        }
        if tlayout.wk.is_some() {
            all_lens.push(hd);
        }
        if let Some(ref rl) = tlayout.rope {
            for r in &rl.ranges {
                all_lens.push(r.len());
            }
        }
        let mut preps: SmallVec<[SerialPrep; 11]> =
            ts.iter().zip(all_lens).map(|(t, len)| SerialPrep::new(t, len)).collect();
        with_views_deadlock_free(&ts, |vs| -> Result<()> {
            let mut slices: SmallVec<[&[f32]; 11]> = SmallVec::with_capacity(vs.len());
            for (prep, v) in preps.iter_mut().zip(vs) {
                slices.push(prep.as_slice(v, OP)?);
            }
            let cfg = QkvKernelCfg {
                qk_norm: p.qk_norm,
                wq: tlayout.wq.as_ref().map(|(i, _)| slices[*i]),
                wk: tlayout.wk.as_ref().map(|(i, _)| slices[*i]),
                eps_q: p.eps_q,
                eps_k: p.eps_k,
                rope: tlayout.rope.as_ref().map(|rl| RopeTables {
                    ch: slices[rl.idxs[0]],
                    sh: slices[rl.idxs[1]],
                    cw: slices[rl.idxs[2]],
                    sw: slices[rl.idxs[3]],
                    gh: rl.gh,
                    gw: rl.gw,
                    q: hd / 4,
                }),
            };
            run_serial(
                slices[0],
                [g_idx[0].map(|i| slices[i]), g_idx[1].map(|i| slices[i]), g_idx[2].map(|i| slices[i])],
                r_idx.map(|i| slices[i]),
                &cfg,
                &mut dqkv_vec,
                &mut dwq_parts,
                &mut dwk_parts,
                &mut serial_gp,
            );
            Ok(())
        })?;
    } else {
        // Pre-allocate flat table buffer + strided/F16 primary scratch + per-block large-head scratch BEFORE locking.
        let mut tab_buf = FlatBuf::alloc(tlayout.total_len);
        let mut preallocs: SmallVec<[ParPrealloc; 5]> =
            (0..n_primary).map(|i| ParInput::prealloc(ts[i], primary_lens[i])).collect();
        let mut par_gp: Vec<Vec<f32>> =
            if need_gp_scratch { (0..n_blocks).map(|_| vec![0.0f32; hd]).collect() } else { Vec::new() };

        // Gather ALL tables and prepare ALL primary inputs together under ONE deduplicated deadlock-free guard.
        let primary_ins: SmallVec<[ParInput<'_>; 5]> = with_views_deadlock_free(&ts, |vs| -> Result<_> {
            tlayout.gather_from_views(vs, tab_buf.as_mut_slice(), OP)?;
            let mut out = SmallVec::with_capacity(n_primary);
            for (i, (range, scratch)) in preallocs.drain(..).enumerate() {
                out.push(ParInput::finalize_under_lock(ts[i], &vs[i], range, scratch, OP)?);
            }
            Ok(out)
        })?;

        let mut locked_ts: SmallVec<[&Tensor; 5]> = SmallVec::new();
        let mut locked_ranges: SmallVec<[Range<usize>; 5]> = SmallVec::new();
        let mut locked_gens: SmallVec<[u64; 5]> = SmallVec::new();
        let mut primary_li: SmallVec<[Option<usize>; 5]> = SmallVec::with_capacity(n_primary);
        for inp in &primary_ins {
            match inp {
                ParInput::Locked(t, r, g) => {
                    primary_li.push(Some(locked_ts.len()));
                    locked_ts.push(*t);
                    locked_ranges.push(r.clone());
                    locked_gens.push(*g);
                }
                ParInput::Owned(_) => primary_li.push(None),
            }
        }

        let dqkv_ptr = SendPtr(dqkv_vec.as_mut_ptr());
        let dwq_ptrs: Vec<SendPtr<f32>> = dwq_parts.iter_mut().map(|v| SendPtr(v.as_mut_ptr())).collect();
        let dwk_ptrs: Vec<SendPtr<f32>> = dwk_parts.iter_mut().map(|v| SendPtr(v.as_mut_ptr())).collect();
        let gp_ptrs: Vec<SendPtr<f32>> = par_gp.iter_mut().map(|v| SendPtr(v.as_mut_ptr())).collect();
        let ok = AtomicBool::new(true);

        {
            let cfg = tlayout.as_cfg(p, tab_buf.as_slice());
            run_par(n_blocks, true, |blk| {
                if !ok.load(Ordering::Relaxed) {
                    return;
                }
                let tok0 = blk * toks_per_block;
                let tok1 = (tok0 + toks_per_block).min(total_tokens);
                // SAFETY: block `blk` owns disjoint `dqkv` rows `tok0..tok1`, distinct `dw*_parts[blk]`,
                // and distinct `par_gp[blk]`; all sizes validated <= `isize::MAX`.
                let dqkv_blk = need_dqkv.then(|| unsafe {
                    std::slice::from_raw_parts_mut(
                        dqkv_ptr.ptr().add(tok0 * three_d),
                        (tok1 - tok0) * three_d,
                    )
                });
                let dwq_blk =
                    need_dwq.then(|| unsafe { std::slice::from_raw_parts_mut(dwq_ptrs[blk].ptr(), hd) });
                let dwk_blk =
                    need_dwk.then(|| unsafe { std::slice::from_raw_parts_mut(dwk_ptrs[blk].ptr(), hd) });
                let gp_blk: &mut [f32] = if need_gp_scratch {
                    unsafe { std::slice::from_raw_parts_mut(gp_ptrs[blk].ptr(), hd) }
                } else {
                    &mut []
                };

                let run_with = |qkv_s: &[f32], gs: [Option<&[f32]>; 3], r_s: Option<&[f32]>| {
                    qkv_bwd_block(
                        qkv_s, gs, r_s, &cfg, dqkv_blk, dwq_blk, dwk_blk, gp_blk, tok0, tok1, b, n, h, hd,
                    );
                };

                if locked_ts.is_empty() {
                    let slice_owned = |pi: usize| -> &[f32] {
                        match &primary_ins[pi] {
                            ParInput::Owned(s) => &s[..],
                            ParInput::Locked(..) => unreachable!(),
                        }
                    };
                    run_with(
                        slice_owned(0),
                        [g_idx[0].map(slice_owned), g_idx[1].map(slice_owned), g_idx[2].map(slice_owned)],
                        r_idx.map(slice_owned),
                    );
                } else {
                    let done = try_with_views_dyn(&locked_ts, |vs| {
                        for (i, t) in locked_ts.iter().enumerate() {
                            if t.storage_write_generation() != locked_gens[i] {
                                return false;
                            }
                        }
                        let resolve = |pi: usize| -> Option<&[f32]> {
                            match (&primary_ins[pi], primary_li[pi]) {
                                (ParInput::Owned(s), _) => Some(&s[..]),
                                (_, Some(li)) => f32s(&vs[li], OP).ok()?.get(locked_ranges[li].clone()),
                                _ => None,
                            }
                        };
                        let Some(qkv_s) = resolve(0) else { return false };
                        let mut gs: [Option<&[f32]>; 3] = [None; 3];
                        for k in 0..3 {
                            if let Some(pi) = g_idx[k] {
                                let Some(s) = resolve(pi) else { return false };
                                gs[k] = Some(s);
                            }
                        }
                        let r_s = match r_idx {
                            None => None,
                            Some(pi) => {
                                let Some(s) = resolve(pi) else { return false };
                                Some(s)
                            }
                        };
                        run_with(qkv_s, gs, r_s);
                        true
                    })
                    .unwrap_or(false);
                    if !done {
                        ok.store(false, Ordering::Relaxed);
                    }
                }
            });
        }

        let all_ok = ok.load(Ordering::Acquire) && primary_ins.iter().all(ParInput::check_gen);
        if !all_ok {
            // Concurrent writer intervened: re-snapshot EVERY primary operand AND ALL tables together under
            // ONE deduplicated lock so aliased storage can never produce a torn mix.
            let mut bufs: SmallVec<[PooledSlice<'static>; 5]> =
                primary_lens.iter().map(|&len| PooledSlice::Owned(alloc_uninit(len))).collect();
            with_views_deadlock_free(&ts, |vs| -> Result<()> {
                for (i, b) in bufs.iter_mut().enumerate() {
                    let PooledSlice::Owned(out) = b else { unreachable!() };
                    gather_float_into(&vs[i], out, OP)?;
                }
                tlayout.gather_from_views(vs, tab_buf.as_mut_slice(), OP)?;
                Ok(())
            })?;
            let cfg = tlayout.as_cfg(p, tab_buf.as_slice());
            run_serial(
                &bufs[0],
                [
                    g_idx[0].map(|i| &bufs[i][..]),
                    g_idx[1].map(|i| &bufs[i][..]),
                    g_idx[2].map(|i| &bufs[i][..]),
                ],
                r_idx.map(|i| &bufs[i][..]),
                &cfg,
                &mut dqkv_vec,
                &mut dwq_parts,
                &mut dwk_parts,
                &mut serial_gp,
            );
        }
    }

    let dqkv = need_dqkv
        .then(|| {
            cast_dt(Tensor::from_storage(Storage::Cpu(CpuStorage::F32(dqkv_vec)), qkv.shape().clone())?, dt)
        })
        .transpose()?;
    let dw_q = if need_dwq {
        let sum = tree_sum_vecs(dwq_parts);
        let t = Tensor::from_storage(Storage::Cpu(CpuStorage::F32(sum)), Shape::new(&[hd]))?;
        Some(cast_dt(t, p.w_q.unwrap().dtype())?)
    } else {
        None
    };
    let dw_k = if need_dwk {
        let sum = tree_sum_vecs(dwk_parts);
        let t = Tensor::from_storage(Storage::Cpu(CpuStorage::F32(sum)), Shape::new(&[hd]))?;
        Some(cast_dt(t, p.w_k.unwrap().dtype())?)
    } else {
        None
    };
    Ok((dqkv, dw_q, dw_k))
}
