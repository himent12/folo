//! Fused, deterministic, lock-safe CPU backward driver for [`Tensor::qkv_qk_norm_rope2d`].

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use smallvec::SmallVec;

use crate::cpu::elementwise::SendPtr;
use crate::cpu::reduce::{col_sum_slice, tree_combine};
use crate::cpu::{
    CHUNK, PAR_MIN, PooledSlice, alloc_uninit, alloc_zeroed, f32s, recycle, run_par, snapshot_into,
};
use crate::ops::{try_with_views_dyn, with_views_dyn};
use crate::{CpuStorage, Result, Shape, Storage, Tensor};

use super::kernels::qkv_bwd_block;
use super::{MaybeF32, PackedTables, ParInput, QkvCpuParams, SerialPrep, cast_dt};

fn tree_sum_vecs(parts: Vec<Vec<f32>>) -> Vec<f32> {
    tree_combine(parts, |mut a, b| {
        col_sum_slice(&mut a, &b);
        recycle(b);
        a
    })
    .unwrap_or_default()
}

/// Fused, deterministic, lock-safe CPU backward for [`Tensor::qkv_qk_norm_rope2d`].
///
/// Uses a fixed `(b, n, h, hd)`-only block partition with binary-tree reduction for `dw_q` and `dw_k` so
/// gradients are bitwise reproducible across every Rayon thread count.
pub(crate) fn qkv_qk_norm_rope2d_bwd_cpu(
    qkv: &Tensor,
    p: &QkvCpuParams<'_>,
    grads_in: [Option<&Tensor>; 3],
    rstd_qk: Option<&Tensor>,
    need: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    const OP: &str = "qkv_qk_norm_rope2d_backward";
    let (b, n, h, hd, d) = (p.b, p.n, p.h, p.hd, p.h * p.hd);
    let dt = qkv.dtype();
    let need_dqkv = need[0];
    let need_dwq = need[1] && p.qk_norm && p.w_q.is_some() && grads_in[0].is_some();
    let need_dwk = need[2] && p.qk_norm && p.w_k.is_some() && grads_in[1].is_some();
    if !need_dqkv && !need_dwq && !need_dwk {
        return Ok((None, None, None));
    }

    let qkv_f = MaybeF32::from_tensor(qkv)?;
    let g_f: [Option<MaybeF32<'_>>; 3] = [
        grads_in[0].map(MaybeF32::from_tensor).transpose()?,
        grads_in[1].map(MaybeF32::from_tensor).transpose()?,
        grads_in[2].map(MaybeF32::from_tensor).transpose()?,
    ];
    let need_rstd = p.qk_norm && (grads_in[0].is_some() || grads_in[1].is_some());
    let rstd_f = need_rstd.then(|| MaybeF32::from_tensor(rstd_qk.expect("rstd_qk"))).transpose()?;

    let (packed, _) = PackedTables::gather_with_primary(p, None, OP)?;
    let cfg = packed.as_cfg(p);

    // Fixed thread-count-independent block partition for bitwise reproducibility across thread counts.
    let total_tokens = b * n;
    let total_elems = b * h * n * hd;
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

    // Allocate all outputs before acquiring any storage read guard.
    let mut dqkv_vec = if need_dqkv { alloc_uninit(total_tokens * 3 * d) } else { Vec::new() };
    let mut dwq_parts: Vec<Vec<f32>> =
        if need_dwq { (0..n_blocks).map(|_| alloc_zeroed(hd)).collect() } else { Vec::new() };
    let mut dwk_parts: Vec<Vec<f32>> =
        if need_dwk { (0..n_blocks).map(|_| alloc_zeroed(hd)).collect() } else { Vec::new() };

    let run_serial_on_slices = |qkv_s: &[f32],
                                gs: [Option<&[f32]>; 3],
                                rstd_s: Option<&[f32]>,
                                dqkv_out: &mut [f32],
                                dwq_ps: &mut [Vec<f32>],
                                dwk_ps: &mut [Vec<f32>]| {
        for blk in 0..n_blocks {
            let tok0 = blk * toks_per_block;
            let tok1 = (tok0 + toks_per_block).min(total_tokens);
            let dqkv_blk = need_dqkv.then(|| &mut dqkv_out[tok0 * 3 * d..tok1 * 3 * d]);
            let dwq_blk = dwq_ps.get_mut(blk).map(|v| {
                v.fill(0.0);
                v.as_mut_slice()
            });
            let dwk_blk = dwk_ps.get_mut(blk).map(|v| {
                v.fill(0.0);
                v.as_mut_slice()
            });
            qkv_bwd_block(qkv_s, gs, rstd_s, &cfg, dqkv_blk, dwq_blk, dwk_blk, tok0, tok1, b, n, h, hd);
        }
    };

    let qkv_t = qkv_f.as_tensor();
    let g_ts: [Option<&Tensor>; 3] = std::array::from_fn(|k| g_f[k].as_ref().map(MaybeF32::as_tensor));
    let r_t = rstd_f.as_ref().map(MaybeF32::as_tensor);

    if !parallel {
        let mut ts: SmallVec<[&Tensor; 5]> = smallvec::smallvec![qkv_t];
        let g_idx: [Option<usize>; 3] = std::array::from_fn(|k| {
            g_ts[k].map(|t| {
                let i = ts.len();
                ts.push(t);
                i
            })
        });
        let r_idx = r_t.map(|t| {
            let i = ts.len();
            ts.push(t);
            i
        });
        let mut preps: SmallVec<[SerialPrep; 5]> = ts.iter().map(|t| SerialPrep::new(t)).collect();
        with_views_dyn(&ts, |vs| -> Result<()> {
            let mut slices: SmallVec<[&[f32]; 5]> = SmallVec::with_capacity(vs.len());
            for (prep, v) in preps.iter_mut().zip(vs) {
                slices.push(prep.as_slice(v, OP)?);
            }
            run_serial_on_slices(
                slices[0],
                [g_idx[0].map(|i| slices[i]), g_idx[1].map(|i| slices[i]), g_idx[2].map(|i| slices[i])],
                r_idx.map(|i| slices[i]),
                &mut dqkv_vec,
                &mut dwq_parts,
                &mut dwk_parts,
            );
            Ok(())
        })?;
    } else {
        let qkv_in = ParInput::prepare(qkv_t, OP)?;
        let g_in: [Option<ParInput<'_>>; 3] = [
            g_ts[0].map(|t| ParInput::prepare(t, OP)).transpose()?,
            g_ts[1].map(|t| ParInput::prepare(t, OP)).transpose()?,
            g_ts[2].map(|t| ParInput::prepare(t, OP)).transpose()?,
        ];
        let r_in = r_t.map(|t| ParInput::prepare(t, OP)).transpose()?;

        let mut locked_ts: SmallVec<[&Tensor; 5]> = SmallVec::new();
        let mut locked_ranges: SmallVec<[Range<usize>; 5]> = SmallVec::new();
        let mut locked_gens: SmallVec<[u64; 5]> = SmallVec::new();
        fn reg_locked<'a>(
            inp: &ParInput<'a>,
            ts: &mut SmallVec<[&'a Tensor; 5]>,
            ranges: &mut SmallVec<[Range<usize>; 5]>,
            gens: &mut SmallVec<[u64; 5]>,
        ) -> Option<usize> {
            match inp {
                ParInput::Locked(t, r, g) => {
                    let idx = ts.len();
                    ts.push(*t);
                    ranges.push(r.clone());
                    gens.push(*g);
                    Some(idx)
                }
                ParInput::Owned(_) => None,
            }
        }
        let qkv_li = reg_locked(&qkv_in, &mut locked_ts, &mut locked_ranges, &mut locked_gens);
        let g_li: [Option<usize>; 3] = std::array::from_fn(|k| {
            g_in[k]
                .as_ref()
                .and_then(|inp| reg_locked(inp, &mut locked_ts, &mut locked_ranges, &mut locked_gens))
        });
        let r_li = r_in
            .as_ref()
            .and_then(|inp| reg_locked(inp, &mut locked_ts, &mut locked_ranges, &mut locked_gens));

        let dqkv_ptr = SendPtr(dqkv_vec.as_mut_ptr());
        let dwq_ptrs: Vec<SendPtr<f32>> = dwq_parts.iter_mut().map(|v| SendPtr(v.as_mut_ptr())).collect();
        let dwk_ptrs: Vec<SendPtr<f32>> = dwk_parts.iter_mut().map(|v| SendPtr(v.as_mut_ptr())).collect();
        let ok = AtomicBool::new(true);

        run_par(n_blocks, true, |blk| {
            if !ok.load(Ordering::Relaxed) {
                return;
            }
            let tok0 = blk * toks_per_block;
            let tok1 = (tok0 + toks_per_block).min(total_tokens);
            // SAFETY: block `blk` owns disjoint `dqkv` rows `tok0..tok1` and distinct `dw*_parts[blk]`.
            let dqkv_blk = need_dqkv.then(|| unsafe {
                std::slice::from_raw_parts_mut(dqkv_ptr.ptr().add(tok0 * 3 * d), (tok1 - tok0) * 3 * d)
            });
            let dwq_blk =
                need_dwq.then(|| unsafe { std::slice::from_raw_parts_mut(dwq_ptrs[blk].ptr(), hd) });
            let dwk_blk =
                need_dwk.then(|| unsafe { std::slice::from_raw_parts_mut(dwk_ptrs[blk].ptr(), hd) });

            let run_with = |qkv_s: &[f32], gs: [Option<&[f32]>; 3], r_s: Option<&[f32]>| {
                qkv_bwd_block(qkv_s, gs, r_s, &cfg, dqkv_blk, dwq_blk, dwk_blk, tok0, tok1, b, n, h, hd);
            };

            if locked_ts.is_empty() {
                let ParInput::Owned(qkv_s) = &qkv_in else { unreachable!() };
                let gs: [Option<&[f32]>; 3] = std::array::from_fn(|k| {
                    g_in[k].as_ref().map(|inp| match inp {
                        ParInput::Owned(s) => &s[..],
                        ParInput::Locked(..) => unreachable!(),
                    })
                });
                let r_s = r_in.as_ref().map(|inp| match inp {
                    ParInput::Owned(s) => &s[..],
                    ParInput::Locked(..) => unreachable!(),
                });
                run_with(qkv_s, gs, r_s);
            } else {
                let done = try_with_views_dyn(&locked_ts, |vs| {
                    for (i, t) in locked_ts.iter().enumerate() {
                        if t.storage_write_generation() != locked_gens[i] {
                            return false;
                        }
                    }
                    let slice_of = |li: usize| -> Option<&[f32]> {
                        f32s(&vs[li], OP).ok()?.get(locked_ranges[li].clone())
                    };
                    let Some(qkv_s) = (match (&qkv_in, qkv_li) {
                        (ParInput::Owned(s), _) => Some(&s[..]),
                        (_, Some(li)) => slice_of(li),
                        _ => None,
                    }) else {
                        return false;
                    };
                    let mut gs: [Option<&[f32]>; 3] = [None; 3];
                    for k in 0..3 {
                        if let Some(inp) = &g_in[k] {
                            let Some(s) = (match (inp, g_li[k]) {
                                (ParInput::Owned(s), _) => Some(&s[..]),
                                (_, Some(li)) => slice_of(li),
                                _ => None,
                            }) else {
                                return false;
                            };
                            gs[k] = Some(s);
                        }
                    }
                    let r_s = match (&r_in, r_li) {
                        (None, _) => None,
                        (Some(ParInput::Owned(s)), _) => Some(&s[..]),
                        (Some(_), Some(li)) => {
                            let Some(s) = slice_of(li) else { return false };
                            Some(s)
                        }
                        _ => return false,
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

        let all_ok = ok.load(Ordering::Acquire)
            && qkv_in.check_gen()
            && g_in.iter().all(|o| o.as_ref().is_none_or(ParInput::check_gen))
            && r_in.as_ref().is_none_or(ParInput::check_gen);

        if !all_ok {
            let mut ts: SmallVec<[&Tensor; 5]> = smallvec::smallvec![qkv_t];
            let g_idx: [Option<usize>; 3] = std::array::from_fn(|k| {
                g_ts[k].map(|t| {
                    let i = ts.len();
                    ts.push(t);
                    i
                })
            });
            let r_idx = r_t.map(|t| {
                let i = ts.len();
                ts.push(t);
                i
            });
            let mut bufs: SmallVec<[PooledSlice<'static>; 5]> =
                ts.iter().map(|t| PooledSlice::Owned(alloc_uninit(t.numel()))).collect();
            with_views_dyn(&ts, |vs| -> Result<()> {
                for (v, b) in vs.iter().zip(&mut bufs) {
                    let PooledSlice::Owned(out) = b else { unreachable!() };
                    snapshot_into(f32s(v, OP)?, v.layout, out);
                }
                Ok(())
            })?;
            run_serial_on_slices(
                &bufs[0],
                [
                    g_idx[0].map(|i| &bufs[i][..]),
                    g_idx[1].map(|i| &bufs[i][..]),
                    g_idx[2].map(|i| &bufs[i][..]),
                ],
                r_idx.map(|i| &bufs[i][..]),
                &mut dqkv_vec,
                &mut dwq_parts,
                &mut dwk_parts,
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
