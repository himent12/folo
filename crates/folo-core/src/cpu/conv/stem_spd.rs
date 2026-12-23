//! Fused single-pass CPU FP32 `StemV2`: `space_to_depth_2x2` (`[B, 3, 2·oh, 2·ow]` → block-major `[4, 3]`)
//! followed by `Conv1×1(12 → O) + optional bias + SiLU` without materializing the intermediate SPD tensor.
//!
//! Each output row tiles columns in L1-resident `512`-pixel strips (`12 × 512 × 4 B = 24 KiB` in TLS scratch),
//! deinterleaving the 6 RGB input rows directly into block-major order (`(0,0), (0,1), (1,0), (1,1)` for
//! `R, G, B`) and streaming 4 output channels at a time × 16 pixels per register tile (AVX2+FMA) in exact
//! sequential `k = 0..12` FMA order, with a portable scalar/Wasm fallback.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(target_arch = "x86_64")]
use super::shifted::deint8_even_odd;
use super::with_tls_scratch;
use crate::cpu::elementwise::{SendPtr, silu_epilogue_scalar};
#[cfg(target_arch = "x86_64")]
use crate::cpu::has_avx2_fma;
use crate::cpu::{alloc_uninit, f32s, recycle, run_par, snapshot_into};
use crate::ops::try_with_views_dyn;
use crate::{DType, Result, Tensor};

/// Output columns processed per L1-resident strip (`12 × 512 × 4 B = 24 KiB`).
/// Covers standard 640px (`ow = 320`) and 960px (`ow = 480`) stems in a single row pass with only
/// 4 simultaneous output write streams, avoiding 32-way L1D set-conflict aliasing.
const TILE_W: usize = 512;
const TLS_CAP: usize = 12 * TILE_W;
/// Minimum FLOPs (`2 * B * O * oh * ow * 12`) to dispatch across Rayon threads.
const STEM_PAR_FLOPS: usize = 1 << 19;

thread_local! {
    static STEM_TILE_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Fused CPU F32 inference `StemV2`: computes `SiLU(Conv1×1(space_to_depth_2x2(x), weight, bias))`
/// in a single pass over `x` (`[B, 3, 2·oh, 2·ow]`) without allocating the intermediate 12-channel SPD tensor.
///
/// Returns `Ok(None)` when autograd is recording, any operand is not CPU `F32`, or shapes do not match
/// (`x: [B, 3, even H, even W]`, `weight: [O, 12, 1, 1]`, optional `bias: [O]`, all non-empty).
/// Callers must fall back to `x.space_to_depth_2x2()?.conv2d_act(...)` on `None`.
pub fn try_stem_spd12_silu(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Option<Tensor>> {
    let inputs = [x, weight, bias.unwrap_or(weight)];
    if crate::is_grad_enabled() || inputs.iter().any(|t| !t.device().is_cpu() || t.dtype() != DType::F32) {
        return Ok(None);
    }
    let ([b, 3, h, w], [o, 12, 1, 1]) = (x.dims(), weight.dims()) else { return Ok(None) };
    let (b, h, w, o) = (*b, *h, *w, *o);
    if b == 0
        || o == 0
        || h == 0
        || w == 0
        || !h.is_multiple_of(2)
        || !w.is_multiple_of(2)
        || bias.is_some_and(|t| t.dims() != [o])
    {
        return Ok(None);
    }
    let (oh, ow) = (h / 2, w / 2);
    let Some(out_elems) = b.checked_mul(o).and_then(|v| v.checked_mul(oh)).and_then(|v| v.checked_mul(ow))
    else {
        return Ok(None);
    };
    if out_elems > isize::MAX as usize / size_of::<f32>() {
        return Ok(None);
    }

    let threads = rayon::current_num_threads().max(1);
    let parallel = threads > 1 && out_elems.saturating_mul(24) >= STEM_PAR_FLOPS;
    let x_contig = x.layout().contiguous_range();
    let w_contig = weight.layout().contiguous_range();
    let b_contig = bias.and_then(|t| t.layout().contiguous_range());
    // Allocate output (and any strided scratch buffers) before acquiring storage read guards so even a
    // poisoned pool fill cannot enter Rayon while holding a read lock (`snapshot.rs:29-32`).
    let mut out = alloc_uninit(out_elems);
    if !parallel {
        let mut x_tmp = x_contig.is_none().then(|| alloc_uninit(x.numel()));
        let mut w_tmp = w_contig.is_none().then(|| alloc_uninit(weight.numel()));
        let mut b_tmp = (bias.is_some() && b_contig.is_none()).then(|| alloc_uninit(o));
        let res = try_with_views_dyn(&inputs, |vs| -> Result<()> {
            const OP: &str = "stem_spd12_silu";
            let (xv, wv, bv) = (vs[0], vs[1], vs[2]);
            let xd = match (&x_contig, &mut x_tmp) {
                (Some(r), _) => &f32s(&xv, OP)?[r.clone()],
                (None, Some(buf)) => {
                    snapshot_into(f32s(&xv, OP)?, xv.layout, buf);
                    buf.as_slice()
                }
                _ => unreachable!(),
            };
            let wd = match (&w_contig, &mut w_tmp) {
                (Some(r), _) => &f32s(&wv, OP)?[r.clone()],
                (None, Some(buf)) => {
                    snapshot_into(f32s(&wv, OP)?, wv.layout, buf);
                    buf.as_slice()
                }
                _ => unreachable!(),
            };
            let bd = if bias.is_some() {
                Some(match (&b_contig, &mut b_tmp) {
                    (Some(r), _) => &f32s(&bv, OP)?[r.clone()],
                    (None, Some(buf)) => {
                        snapshot_into(f32s(&bv, OP)?, bv.layout, buf);
                        buf.as_slice()
                    }
                    _ => unreachable!(),
                })
            } else {
                None
            };
            run_stem_spd12_slice(xd, wd, bd, &mut out, b, o, oh, ow, false, 1);
            Ok(())
        });
        if let Some(buf) = x_tmp {
            recycle(buf);
        }
        if let Some(buf) = w_tmp {
            recycle(buf);
        }
        if let Some(buf) = b_tmp {
            recycle(buf);
        }
        match res {
            None => {
                recycle(out);
                return Ok(None);
            }
            Some(Err(err)) => {
                recycle(out);
                return Err(err);
            }
            Some(Ok(())) => return Tensor::from_vec(out, [b, o, oh, ow]).map(Some),
        }
    }

    // Snapshot the tiny weight (`O * 12`) and optional bias (`O`) serially before entering Rayon.
    let mut w_snap = alloc_uninit(weight.numel());
    let mut b_snap = bias.map(|_| alloc_uninit(o));
    if let Some(x_range) = x_contig {
        // Zero-copy parallel path for contiguous `x`: NO `RwLockReadGuard` is held across Rayon.
        // Non-blocking deduplicated `try_with_views_dyn` validates `x`, snapshots `weight`/`bias`, and
        // captures `x`'s write-invalidated generation marker without risking lock-order deadlocks;
        // each leaf band uses `try_read()` and re-validates that marker against `write()` / `write_unversioned()`.
        let x_gen_res = try_with_views_dyn(&inputs, |vs| -> Result<Option<u64>> {
            const OP: &str = "stem_spd12_silu";
            let (xv, wv, bv) = (vs[0], vs[1], vs[2]);
            if f32s(&xv, OP)?.get(x_range.clone()).is_none() {
                return Ok(None);
            }
            snapshot_into(f32s(&wv, OP)?, wv.layout, &mut w_snap);
            if let Some(bd) = &mut b_snap {
                snapshot_into(f32s(&bv, OP)?, bv.layout, bd);
            }
            Ok(Some(x.cell().write_generation()))
        });
        let Some(x_gen) = (match x_gen_res {
            Some(Ok(g)) => g,
            None => None,
            Some(Err(err)) => {
                recycle(w_snap);
                if let Some(bd) = b_snap {
                    recycle(bd);
                }
                recycle(out);
                return Err(err);
            }
        }) else {
            recycle(w_snap);
            if let Some(bd) = b_snap {
                recycle(bd);
            }
            recycle(out);
            return Ok(None);
        };
        let ok = run_stem_spd12_zero_copy(
            x,
            x_range,
            x_gen,
            &w_snap,
            b_snap.as_deref(),
            &mut out,
            b,
            o,
            oh,
            ow,
            threads,
        );
        recycle(w_snap);
        if let Some(bd) = b_snap {
            recycle(bd);
        }
        if !ok {
            recycle(out);
            return Ok(None);
        }
        return Tensor::from_vec(out, [b, o, oh, ow]).map(Some);
    }

    // Non-contiguous `x` view: snapshot serially before dropping all read guards and entering Rayon.
    let mut x_snap = alloc_uninit(x.numel());
    let snap_res = try_with_views_dyn(&inputs, |vs| -> Result<()> {
        const OP: &str = "stem_spd12_silu";
        let (xv, wv, bv) = (vs[0], vs[1], vs[2]);
        snapshot_into(f32s(&xv, OP)?, xv.layout, &mut x_snap);
        snapshot_into(f32s(&wv, OP)?, wv.layout, &mut w_snap);
        if let Some(bd) = &mut b_snap {
            snapshot_into(f32s(&bv, OP)?, bv.layout, bd);
        }
        Ok(())
    });
    match snap_res {
        None => {
            recycle(x_snap);
            recycle(w_snap);
            if let Some(bd) = b_snap {
                recycle(bd);
            }
            recycle(out);
            return Ok(None);
        }
        Some(Err(err)) => {
            recycle(x_snap);
            recycle(w_snap);
            if let Some(bd) = b_snap {
                recycle(bd);
            }
            recycle(out);
            return Err(err);
        }
        Some(Ok(())) => {}
    }
    run_stem_spd12_slice(&x_snap, &w_snap, b_snap.as_deref(), &mut out, b, o, oh, ow, true, threads);
    recycle(x_snap);
    recycle(w_snap);
    if let Some(bd) = b_snap {
        recycle(bd);
    }
    Tensor::from_vec(out, [b, o, oh, ow]).map(Some)
}

#[allow(clippy::too_many_arguments)]
fn run_stem_spd12_zero_copy(
    x: &Tensor,
    x_range: std::ops::Range<usize>,
    x_gen: u64,
    wt: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    b: usize,
    o: usize,
    oh: usize,
    ow: usize,
    threads: usize,
) -> bool {
    let (h, w) = (oh * 2, ow * 2);
    let (hw, ohw, rows) = (h * w, oh * ow, b * oh);
    #[cfg(target_arch = "x86_64")]
    let avx2 = has_avx2_fma();
    let band = if rows >= 4 { (rows / (2 * threads)).clamp(2, 16) } else { rows.max(1) };
    let optr = SendPtr(out.as_mut_ptr());
    let raced = AtomicBool::new(false);
    run_par(rows.div_ceil(band), true, |t| {
        if raced.load(Ordering::Relaxed) {
            return;
        }
        let optr = &optr;
        let (r0, r1) = (t * band, ((t + 1) * band).min(rows));
        // Non-blocking leaf guard: declines immediately on writer contention or generation change.
        let Some(guard) = x.cell().try_read() else {
            raced.store(true, Ordering::Relaxed);
            return;
        };
        if x.cell().write_generation() != x_gen {
            raced.store(true, Ordering::Relaxed);
            return;
        }
        let Ok(xs) = guard.as_cpu("stem_spd12_silu").and_then(|c| c.as_f32("stem_spd12_silu")) else {
            raced.store(true, Ordering::Relaxed);
            return;
        };
        let Some(x_slice) = xs.get(x_range.clone()) else {
            raced.store(true, Ordering::Relaxed);
            return;
        };
        run_band(x_slice, wt, bias, optr.0, r0..r1, o, oh, hw, w, ohw, ow, {
            #[cfg(target_arch = "x86_64")]
            {
                avx2
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        });
    });
    !raced.load(Ordering::Relaxed) && x.cell().write_generation() == x_gen
}

#[allow(clippy::too_many_arguments)]
fn run_stem_spd12_slice(
    x: &[f32],
    wt: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    b: usize,
    o: usize,
    oh: usize,
    ow: usize,
    parallel: bool,
    threads: usize,
) {
    let (h, w) = (oh * 2, ow * 2);
    let (hw, ohw, rows) = (h * w, oh * ow, b * oh);
    #[cfg(target_arch = "x86_64")]
    let avx2 = has_avx2_fma();
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    let band = if parallel && rows >= 4 { (rows / (2 * threads)).clamp(2, 16) } else { rows.max(1) };
    let optr = SendPtr(out.as_mut_ptr());
    run_par(rows.div_ceil(band), parallel, |t| {
        let optr = &optr;
        let (r0, r1) = (t * band, ((t + 1) * band).min(rows));
        run_band(x, wt, bias, optr.0, r0..r1, o, oh, hw, w, ohw, ow, avx2);
    });
}

#[allow(clippy::too_many_arguments)]
fn run_band(
    x: &[f32],
    wt: &[f32],
    bias: Option<&[f32]>,
    out: *mut f32,
    rows: std::ops::Range<usize>,
    o: usize,
    oh: usize,
    hw: usize,
    w: usize,
    ohw: usize,
    ow: usize,
    avx2: bool,
) {
    let strip = ow.min(TILE_W).next_multiple_of(16);
    with_tls_scratch(&STEM_TILE_SCRATCH, TLS_CAP, |buf| {
        let need = 12 * strip;
        if buf.len() < need {
            buf.resize(need, 0.0);
        }
        let tile = &mut buf[..need];
        for r in rows {
            let (img, oy) = (r / oh, r % oh);
            let x_img = &x[img * 3 * hw..(img + 1) * 3 * hw];
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: AVX2+FMA detected; `(img, 0..o, oy)` output rows are disjointly owned by this task.
                unsafe {
                    stem_spd12_row_avx2(x_img, wt, bias, out, img, oy, o, hw, w, ohw, ow, tile, strip);
                }
                continue;
            }
            let _ = avx2;
            // SAFETY: `(img, 0..o, oy)` output rows are disjointly owned by this task.
            unsafe {
                stem_spd12_row_scalar(x_img, wt, bias, out, img, oy, o, hw, w, ohw, ow, tile, strip);
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
unsafe fn stem_spd12_row_scalar(
    x_img: &[f32],
    wt: &[f32],
    bias: Option<&[f32]>,
    out: *mut f32,
    img: usize,
    oy: usize,
    o: usize,
    hw: usize,
    w: usize,
    ohw: usize,
    ow: usize,
    tile: &mut [f32],
    strip: usize,
) {
    let (y0, y1) = ((2 * oy) * w, (2 * oy + 1) * w);
    let mut x0 = 0;
    while x0 < ow {
        let tlen = (ow - x0).min(TILE_W);
        for ch in 0..3 {
            let r0 = &x_img[ch * hw + y0 + 2 * x0..][..2 * tlen];
            let r1 = &x_img[ch * hw + y1 + 2 * x0..][..2 * tlen];
            for i in 0..tlen {
                tile[ch * strip + i] = r0[2 * i];
                tile[(3 + ch) * strip + i] = r0[2 * i + 1];
                tile[(6 + ch) * strip + i] = r1[2 * i];
                tile[(9 + ch) * strip + i] = r1[2 * i + 1];
            }
        }
        for oc in 0..o {
            let wrow = &wt[oc * 12..(oc + 1) * 12];
            let bv = bias.map_or(0.0, |b| b[oc]);
            let has_bias = bias.is_some();
            // SAFETY: `(img, oc, oy)` row slice of length `ow` is disjointly owned by this task.
            let dst =
                unsafe { std::slice::from_raw_parts_mut(out.add((img * o + oc) * ohw + oy * ow + x0), tlen) };
            for (i, d) in dst.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for k in 0..12 {
                    acc += wrow[k] * tile[k * strip + i];
                }
                if has_bias {
                    acc += bv;
                }
                *d = silu_epilogue_scalar(acc);
            }
        }
        x0 += tlen;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn stem_spd12_row_avx2(
    x_img: &[f32],
    wt: &[f32],
    bias: Option<&[f32]>,
    out: *mut f32,
    img: usize,
    oy: usize,
    o: usize,
    hw: usize,
    w: usize,
    ohw: usize,
    ow: usize,
    tile: &mut [f32],
    strip: usize,
) {
    use std::arch::x86_64::*;

    let (y0, y1) = ((2 * oy) * w, (2 * oy + 1) * w);
    let mut x0 = 0;
    while x0 < ow {
        let tlen = (ow - x0).min(TILE_W);
        let tpad = tlen.next_multiple_of(16);
        let vec8 = tlen / 8 * 8;
        let tptr = tile.as_mut_ptr();
        for ch in 0..3 {
            let r0 = &x_img[ch * hw + y0 + 2 * x0..][..2 * tlen];
            let r1 = &x_img[ch * hw + y1 + 2 * x0..][..2 * tlen];
            let mut i = 0;
            while i < vec8 {
                // SAFETY: `2 * (i + 8) <= 2 * tlen` and `i + 8 <= strip`.
                unsafe {
                    let (e0, o0) = deint8_even_odd(r0.as_ptr().add(2 * i));
                    _mm256_storeu_ps(tptr.add(ch * strip + i), e0);
                    _mm256_storeu_ps(tptr.add((3 + ch) * strip + i), o0);
                    let (e1, o1) = deint8_even_odd(r1.as_ptr().add(2 * i));
                    _mm256_storeu_ps(tptr.add((6 + ch) * strip + i), e1);
                    _mm256_storeu_ps(tptr.add((9 + ch) * strip + i), o1);
                }
                i += 8;
            }
            while i < tlen {
                tile[ch * strip + i] = r0[2 * i];
                tile[(3 + ch) * strip + i] = r0[2 * i + 1];
                tile[(6 + ch) * strip + i] = r1[2 * i];
                tile[(9 + ch) * strip + i] = r1[2 * i + 1];
                i += 1;
            }
            if tlen < tpad {
                for phase in [0, 3, 6, 9] {
                    tile[(phase + ch) * strip + tlen..(phase + ch) * strip + tpad].fill(0.0);
                }
            }
        }

        let mut oc = 0;
        while oc + 4 <= o {
            let b4: Option<[f32; 4]> = bias.map(|b| [b[oc], b[oc + 1], b[oc + 2], b[oc + 3]]);
            // SAFETY: 4 output rows `(img, oc..oc+4, oy)` are disjointly owned; `wt` covers `(oc + 4) * 12`.
            unsafe {
                let dsts = std::array::from_fn(|j| out.add((img * o + oc + j) * ohw + oy * ow + x0));
                stem_spd12_oc_avx2::<4>(tile, strip, &wt[oc * 12..(oc + 4) * 12], b4, dsts, tlen, tpad);
            }
            oc += 4;
        }
        while oc < o {
            let b1: Option<[f32; 1]> = bias.map(|b| [b[oc]]);
            // SAFETY: output row `(img, oc, oy)` is disjointly owned; `wt` covers `(oc + 1) * 12`.
            unsafe {
                let dsts = [out.add((img * o + oc) * ohw + oy * ow + x0)];
                stem_spd12_oc_avx2::<1>(tile, strip, &wt[oc * 12..(oc + 1) * 12], b1, dsts, tlen, tpad);
            }
            oc += 1;
        }
        x0 += tlen;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn stem_spd12_oc_avx2<const O: usize>(
    tile: &[f32],
    strip: usize,
    wt: &[f32],
    bias: Option<[f32; O]>,
    dsts: [*mut f32; O],
    tlen: usize,
    tpad: usize,
) {
    use std::arch::x86_64::*;

    debug_assert!(tpad.is_multiple_of(16) && tlen <= tpad && tpad <= strip && tile.len() >= 12 * strip);
    debug_assert!(wt.len() >= O * 12);
    let has_bias = bias.is_some();
    let vbs: [__m256; O] = std::array::from_fn(|j| _mm256_set1_ps(bias.map_or(0.0, |b| b[j])));
    // SAFETY: `wt.len() >= O * 12` asserted above.
    let ws: [*const f32; O] = std::array::from_fn(|j| unsafe { wt.as_ptr().add(j * 12) });
    let tptr = tile.as_ptr();
    let mut tmp = [0.0f32; 16];
    for tx in (0..tpad).step_by(16) {
        let mut acc = [[_mm256_setzero_ps(); 2]; O];
        // SAFETY: `tx + 16 <= tpad <= strip`, `tile.len() >= 12 * strip`, and `ws[j]` has 12 floats.
        unsafe {
            for k in 0..12 {
                let tp = tptr.add(k * strip + tx);
                let (g0, g1) = (_mm256_loadu_ps(tp), _mm256_loadu_ps(tp.add(8)));
                for j in 0..O {
                    let a = _mm256_broadcast_ss(&*ws[j].add(k));
                    acc[j][0] = _mm256_fmadd_ps(a, g0, acc[j][0]);
                    acc[j][1] = _mm256_fmadd_ps(a, g1, acc[j][1]);
                }
            }
            for j in 0..O {
                let (mut v0, mut v1) = (acc[j][0], acc[j][1]);
                if has_bias {
                    v0 = _mm256_add_ps(v0, vbs[j]);
                    v1 = _mm256_add_ps(v1, vbs[j]);
                }
                v0 = crate::cpu::elementwise::silu8(v0);
                v1 = crate::cpu::elementwise::silu8(v1);
                if tx + 16 <= tlen {
                    let d = dsts[j].add(tx);
                    _mm256_storeu_ps(d, v0);
                    _mm256_storeu_ps(d.add(8), v1);
                } else {
                    _mm256_storeu_ps(tmp.as_mut_ptr(), v0);
                    _mm256_storeu_ps(tmp.as_mut_ptr().add(8), v1);
                    std::ptr::copy_nonoverlapping(tmp.as_ptr(), dsts[j].add(tx), tlen - tx);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Conv2dParams, UnaryOp, no_grad, rng::Rng};

    #[test]
    fn stem_spd12_silu_matches_reference_across_batches_shapes_and_threads() -> Result<()> {
        let mut rng = Rng::seed(4201);
        let p = Conv2dParams { stride: [1, 1], padding: [0, 0], dilation: [1, 1], groups: 1 };
        for (b, o, h, w) in [
            (1, 32, 640, 640),
            (1, 32, 384, 640),
            (1, 16, 192, 320),
            (1, 16, 4, 1060),
            (4, 32, 64, 96),
            (2, 19, 34, 50),
            (1, 7, 14, 18),
            (1, 3, 2, 2),
        ] {
            // Test both contiguous and strided (`narrow`) inputs to exercise both zero-copy and snapshot paths.
            for strided in [false, true] {
                let x = if strided {
                    Tensor::randn([b, 3, h, w + 1], 0.0, 0.7, &mut rng).narrow(3, 1, w)?
                } else {
                    Tensor::randn([b, 3, h, w], 0.0, 0.7, &mut rng)
                };
                let wt = Tensor::randn([o, 12, 1, 1], 0.0, 0.2, &mut rng);
                let bias = Tensor::randn([o + 1], 0.0, 0.3, &mut rng).narrow(0, 1, o)?;
                // Under grad mode, must decline.
                assert!(try_stem_spd12_silu(&x, &wt, Some(&bias))?.is_none());

                let _ng = no_grad();
                let spd = x.space_to_depth_2x2()?;
                for opt_b in [Some(&bias), None] {
                    let want = spd.conv2d_act(&wt, opt_b, &p, Some(UnaryOp::Silu))?.to_vec::<f32>()?;
                    let got_1 =
                        rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
                            let _ng = no_grad();
                            try_stem_spd12_silu(&x, &wt, opt_b)?.expect("eligible stem").to_vec::<f32>()
                        })?;
                    let got_4 =
                        rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(|| {
                            let _ng = no_grad();
                            try_stem_spd12_silu(&x, &wt, opt_b)?.expect("eligible stem").to_vec::<f32>()
                        })?;
                    assert_eq!(got_1.len(), want.len());
                    assert!(
                        got_1.iter().zip(&got_4).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "1t vs 4t determinism mismatch for ({b}, {o}, {h}, {w}) strided={strided}"
                    );
                    for (idx, (&a, &e)) in got_1.iter().zip(&want).enumerate() {
                        let err = (a - e).abs();
                        assert!(
                            err <= 1e-5,
                            "({b},{o},{h},{w}) strided={strided}[{idx}]: got {a}, want {e}, err {err}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn stem_spd12_silu_declines_invalid_inputs_and_handles_poison_uninit() -> Result<()> {
        let _ng = no_grad();
        let wt = Tensor::zeros([16, 12, 1, 1]);
        let bias = Tensor::zeros([16]);
        for bad in [
            Tensor::zeros([1, 4, 32, 32]),
            Tensor::zeros([1, 3, 31, 32]),
            Tensor::zeros([1, 3, 32, 31]),
            Tensor::zeros([1, 3, 32, 32]).to_dtype(DType::F16)?,
        ] {
            assert!(try_stem_spd12_silu(&bad, &wt, Some(&bias))?.is_none());
        }
        assert!(
            try_stem_spd12_silu(&Tensor::zeros([1, 3, 32, 32]), &Tensor::zeros([16, 12, 3, 3]), Some(&bias))?
                .is_none()
        );
        assert!(
            try_stem_spd12_silu(&Tensor::zeros([1, 3, 32, 32]), &wt, Some(&Tensor::zeros([15])))?.is_none()
        );

        // Verify no deadlock or uninit leakage when `poison_uninit(true)` is active.
        let mut rng = Rng::seed(99);
        let x = Tensor::randn([2, 3, 64, 64], 0.0, 0.5, &mut rng);
        let w = Tensor::randn([32, 12, 1, 1], 0.0, 0.2, &mut rng);
        let b = Tensor::randn([32], 0.0, 0.1, &mut rng);
        let p = Conv2dParams { stride: [1, 1], padding: [0, 0], dilation: [1, 1], groups: 1 };
        let want =
            x.space_to_depth_2x2()?.conv2d_act(&w, Some(&b), &p, Some(UnaryOp::Silu))?.to_vec::<f32>()?;
        crate::cpu::poison_uninit(true);
        let got = try_stem_spd12_silu(&x, &w, Some(&b));
        crate::cpu::poison_uninit(false);
        let got = got?.expect("poisoned stem").to_vec::<f32>()?;
        assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-5));

        // Verify batch-offset contiguous slice (`narrow(0, 1, 1)`) matches reference across 1t/4t.
        let x_off = x.narrow(0, 1, 1)?;
        let want_off =
            x_off.space_to_depth_2x2()?.conv2d_act(&w, Some(&b), &p, Some(UnaryOp::Silu))?.to_vec::<f32>()?;
        for threads in [1, 4] {
            let got_off =
                rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                    let _ng = no_grad();
                    try_stem_spd12_silu(&x_off, &w, Some(&b))?.expect("offset stem").to_vec::<f32>()
                })?;
            assert!(got_off.iter().zip(&want_off).all(|(a, b)| (a - b).abs() <= 1e-5));
        }
        Ok(())
    }

    #[test]
    fn stem_spd12_scalar_path_matches_portable_non_fma_rounding() {
        // Invoke the portable scalar stem directly on AVX2 hosts too, pinning non-FMA rounding
        // matching `gemm/kernel.rs`: `(-2^46) + (2^23 + 1) * (2^23 - 1)` rounds the product to `2^46`
        // before adding, giving `0.0` (whereas FMA would produce `-1.0` -> `SiLU(-1.0) ≈ -0.2689`).
        let (o, oh, ow) = (1, 1, 1);
        let (h, w) = (oh * 2, ow * 2);
        let mut x = vec![0.0f32; 3 * h * w];
        // Channel 0 top-left `(0, 0)` maps to `k = 0`; channel 1 top-left `(0, 0)` maps to `k = 1`.
        x[0] = -((1u64 << 46) as f32);
        x[h * w] = ((1u32 << 23) - 1) as f32;
        let mut wt = vec![0.0f32; 12];
        wt[0] = 1.0;
        wt[1] = ((1u32 << 23) + 1) as f32;
        let mut out = vec![f32::NAN; o * oh * ow];
        run_band(&x, &wt, None, out.as_mut_ptr(), 0..1, o, oh, h * w, w, oh * ow, ow, false);
        assert_eq!(out[0].to_bits(), 0.0f32.to_bits(), "expected portable non-FMA 0.0, got {}", out[0]);

        // Also check scalar path against direct f32 reference on a multi-strip row (`ow = 530 > TILE_W`).
        let mut rng = Rng::seed(777);
        let (o, oh, ow) = (5, 2, 530);
        let (h, w) = (oh * 2, ow * 2);
        let x = Tensor::randn([1, 3, h, w], 0.0, 0.6, &mut rng);
        let wt_t = Tensor::randn([o, 12, 1, 1], 0.0, 0.25, &mut rng);
        let bias_t = Tensor::randn([o], 0.0, 0.3, &mut rng);
        let xv = x.to_vec::<f32>().unwrap();
        let wv = wt_t.to_vec::<f32>().unwrap();
        let bv = bias_t.to_vec::<f32>().unwrap();
        let mut out = vec![0.0f32; o * oh * ow];
        run_band(&xv, &wv, Some(&bv), out.as_mut_ptr(), 0..oh, o, oh, h * w, w, oh * ow, ow, false);
        let _ng = no_grad();
        let p = Conv2dParams { stride: [1, 1], padding: [0, 0], dilation: [1, 1], groups: 1 };
        let want = x
            .space_to_depth_2x2()
            .unwrap()
            .conv2d_act(&wt_t, Some(&bias_t), &p, Some(UnaryOp::Silu))
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!(out.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-5));
    }
}
