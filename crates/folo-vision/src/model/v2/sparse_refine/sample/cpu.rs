//! Lock-safe, zero-Rayon-under-guard CPU bilinear 9-point sampler kernels for
//! [`super::sample_9pt_level`].

use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::backend::View;
use folo_core::{CpuStorage, DType, Error as CoreError, Result as CoreResult, Tensor, f16};
use rayon::prelude::*;

pub(super) const PAR_ELEMS_THRESHOLD: usize = 32_768;

#[cfg(not(target_arch = "wasm32"))]
const LOCK_SPIN_YIELDS: usize = 256;
#[cfg(not(target_arch = "wasm32"))]
const LOCK_RETRY_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(250);

/// Bounded deadlock-free retry helper: yields briefly for transient multi-thread contention, then
/// sleeps in short slices up to `LOCK_RETRY_TIMEOUT` before returning a clean backend error on
/// irrecoverable contention (e.g. a nested same-thread Rayon writer/reader cycle).
fn retry_bounded<R>(op: &'static str, mut attempt: impl FnMut() -> Option<R>) -> CoreResult<R> {
    #[cfg(target_arch = "wasm32")]
    {
        attempt().ok_or_else(|| CoreError::Backend {
            backend: "cpu",
            msg: format!("{op}: tensor storage is write-locked by an active caller on this thread"),
        })
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        for _ in 0..LOCK_SPIN_YIELDS {
            if let Some(res) = attempt() {
                return Ok(res);
            }
            std::thread::yield_now();
        }
        let start = std::time::Instant::now();
        loop {
            if let Some(res) = attempt() {
                return Ok(res);
            }
            if start.elapsed() >= LOCK_RETRY_TIMEOUT {
                return Err(CoreError::Backend {
                    backend: "cpu",
                    msg: format!(
                        "{op}: timed out waiting for write-locked tensor storage \
                         (possible nested same-thread writer/reader contention)"
                    ),
                });
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// Acquire deduplicated non-blocking read views across `ts`, dropping partial guards and backing off
/// up to `LOCK_RETRY_TIMEOUT`. Never enter Rayon or re-entrant tensor ops inside `f`.
fn try_with_views_bounded<R>(
    op: &'static str,
    ts: &[&Tensor],
    f: impl FnOnce(&[View<'_>]) -> CoreResult<R>,
) -> CoreResult<R> {
    let mut f = Some(f);
    retry_bounded(op, || Tensor::try_with_views(ts, |views| (f.take().unwrap())(views)))?
}

fn copy_strided_to_f32<T: Copy>(
    src: &[T],
    dims: &[usize],
    strides: &[usize],
    offset: usize,
    dst: &mut [f32],
    to_f32: impl Fn(T) -> f32 + Copy,
) {
    if dst.is_empty() {
        return;
    }
    if dims.is_empty() {
        dst[0] = to_f32(src[offset]);
        return;
    }
    if dims.len() == 1 {
        let st = strides[0];
        if st == 1 {
            for (d, &s) in dst.iter_mut().zip(&src[offset..offset + dims[0]]) {
                *d = to_f32(s);
            }
        } else {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = to_f32(src[offset + i * st]);
            }
        }
        return;
    }
    let inner: usize = dims[1..].iter().product();
    let st0 = strides[0];
    for (i, chunk) in dst.chunks_exact_mut(inner).enumerate() {
        copy_strided_to_f32(src, &dims[1..], &strides[1..], offset + i * st0, chunk, to_f32);
    }
}

/// Serial, zero-Rayon gather of an `F32` or `F16` CPU view (contiguous or strided) into `dst`.
fn gather_cpu_f32_into(v: &View<'_>, dst: &mut [f32], op: &'static str) -> CoreResult<()> {
    let cpu = v.storage.as_cpu(op)?;
    if !v.layout.fits(cpu.len()) {
        return Err(CoreError::InvalidShape {
            op,
            shape: v.layout.shape().clone(),
            msg: "view exceeds storage bounds".into(),
        });
    }
    if v.layout.numel() != dst.len() {
        return Err(CoreError::InvalidShape {
            op,
            shape: v.layout.shape().clone(),
            msg: format!("expected {} elements, got {}", dst.len(), v.layout.numel()),
        });
    }
    if dst.is_empty() {
        return Ok(());
    }
    match cpu {
        CpuStorage::F32(src) => {
            if let Some(range) = v.layout.contiguous_range() {
                dst.copy_from_slice(&src[range]);
            } else {
                copy_strided_to_f32(src, v.layout.dims(), v.layout.strides(), v.layout.offset(), dst, |x| x);
            }
            Ok(())
        }
        CpuStorage::F16(src) => {
            if let Some(range) = v.layout.contiguous_range() {
                for (d, &s) in dst.iter_mut().zip(&src[range]) {
                    *d = s.to_f32();
                }
            } else {
                copy_strided_to_f32(src, v.layout.dims(), v.layout.strides(), v.layout.offset(), dst, |x| {
                    x.to_f32()
                });
            }
            Ok(())
        }
        other => Err(CoreError::UnsupportedDType { op, dtype: other.dtype() }),
    }
}

/// Either a zero-copy contiguous `F32` view range (verified under per-task locks) or an owned serial
/// snapshot gathered under the initial deduplicated read guard (used for `F16` / non-contiguous views).
enum PreparedInput {
    Borrowed(Range<usize>),
    Owned(Vec<f32>),
}

impl PreparedInput {
    fn prealloc_scratch(t: &Tensor, elems: usize) -> Option<Vec<f32>> {
        if t.dtype() == DType::F32 && t.layout().contiguous_range().is_some() {
            None
        } else {
            Some(vec![0.0f32; elems])
        }
    }

    fn prepare(v: &View<'_>, scratch: Option<Vec<f32>>, elems: usize, op: &'static str) -> CoreResult<Self> {
        let cpu = v.storage.as_cpu(op)?;
        if !v.layout.fits(cpu.len()) {
            return Err(CoreError::InvalidShape {
                op,
                shape: v.layout.shape().clone(),
                msg: "view exceeds storage bounds".into(),
            });
        }
        if let CpuStorage::F32(_) = cpu
            && let Some(range) = v.layout.contiguous_range()
            && range.len() == elems
        {
            return Ok(Self::Borrowed(range));
        }
        let mut buf = scratch.unwrap_or_else(|| vec![0.0f32; elems]);
        gather_cpu_f32_into(v, &mut buf, op)?;
        Ok(Self::Owned(buf))
    }

    fn as_serial_slice<'a>(
        v: &View<'a>,
        scratch: &'a mut Option<Vec<f32>>,
        elems: usize,
        op: &'static str,
    ) -> CoreResult<&'a [f32]> {
        let cpu = v.storage.as_cpu(op)?;
        if !v.layout.fits(cpu.len()) {
            return Err(CoreError::InvalidShape {
                op,
                shape: v.layout.shape().clone(),
                msg: "view exceeds storage bounds".into(),
            });
        }
        if let CpuStorage::F32(src) = cpu
            && let Some(range) = v.layout.contiguous_range()
            && range.len() == elems
        {
            return Ok(&src[range]);
        }
        let buf = scratch.get_or_insert_with(|| vec![0.0f32; elems]);
        gather_cpu_f32_into(v, buf, op)?;
        Ok(buf.as_slice())
    }
}

fn borrowed_f32_slice<'a>(v: &View<'a>, range: &Range<usize>, op: &'static str) -> CoreResult<&'a [f32]> {
    let data = v.storage.as_cpu(op)?.as_f32(op)?;
    data.get(range.clone()).ok_or_else(|| CoreError::InvalidShape {
        op,
        shape: v.layout.shape().clone(),
        msg: "view exceeds storage bounds".into(),
    })
}

#[derive(Clone, Copy)]
struct BilinearTap {
    p00: usize,
    p01: usize,
    p10: usize,
    p11: usize,
    wx0: f32,
    wx1: f32,
    wy0: f32,
    wy1: f32,
    in_x: bool,
    in_y: bool,
}

#[inline]
fn decode_bilinear_tap(px: f32, py: f32, h: usize, w: usize, stride: f32) -> BilinearTap {
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    let raw_x = px / stride - 0.5;
    let raw_y = py / stride - 0.5;
    // Match folo-core's `clamp(0.0, max)` (`min_num(max_num(raw, 0.0), max)`): NaN maps cleanly to 0.0.
    let gx = raw_x.max(0.0).min(max_x);
    let gy = raw_y.max(0.0).min(max_y);
    let x0 = (gx.floor() as usize).min(w - 1);
    let y0 = (gy.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx1 = gx - x0 as f32;
    let wy1 = gy - y0 as f32;
    let wx0 = 1.0 - wx1;
    let wy0 = 1.0 - wy1;
    let row0 = y0 * w;
    let row1 = y1 * w;
    BilinearTap {
        p00: row0 + x0,
        p01: row0 + x1,
        p10: row1 + x0,
        p11: row1 + x1,
        wx0,
        wx1,
        wy0,
        wy1,
        in_x: !raw_x.is_nan() && raw_x >= 0.0 && raw_x <= max_x,
        in_y: !raw_y.is_nan() && raw_y >= 0.0 && raw_y <= max_y,
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_sample_9pt_fwd_range(
    feat: &[f32],
    px: &[f32],
    py: &[f32],
    [d_s, h, w]: [usize; 3],
    k: usize,
    stride: f32,
    bk0: usize,
    out_slice: &mut [f32],
) {
    let hw = h * w;
    let m = k * 9;
    let q_out = 9 * d_s;
    for (local_q, out_q) in out_slice.chunks_mut(q_out).enumerate() {
        let bk = bk0 + local_q;
        let bi = bk / k;
        let ki = bk - bi * k;
        let m0 = bi * m + ki * 9;
        let mut taps = [BilinearTap {
            p00: 0,
            p01: 0,
            p10: 0,
            p11: 0,
            wx0: 0.0,
            wx1: 0.0,
            wy0: 0.0,
            wy1: 0.0,
            in_x: false,
            in_y: false,
        }; 9];
        for pi in 0..9 {
            taps[pi] = decode_bilinear_tap(px[m0 + pi], py[m0 + pi], h, w, stride);
        }
        let feat_b = &feat[bi * d_s * hw..(bi + 1) * d_s * hw];
        for ci in 0..d_s {
            let fc = &feat_b[ci * hw..(ci + 1) * hw];
            let dst = &mut out_q[ci * 9..(ci + 1) * 9];
            for (d, &t) in dst.iter_mut().zip(&taps) {
                let w00 = t.wy0 * t.wx0;
                let w01 = t.wy0 * t.wx1;
                let w10 = t.wy1 * t.wx0;
                let w11 = t.wy1 * t.wx1;
                *d = w11.mul_add(fc[t.p11], w10.mul_add(fc[t.p10], w01.mul_add(fc[t.p01], w00 * fc[t.p00])));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_sample_9pt_bwd_batch(
    feat_b: Option<&[f32]>,
    px_b: &[f32],
    py_b: &[f32],
    grad_b: &[f32],
    mut df_b: Option<&mut [f32]>,
    mut dpx_b: Option<&mut [f32]>,
    mut dpy_b: Option<&mut [f32]>,
    [d_s, h, w]: [usize; 3],
    k: usize,
    stride: f32,
) {
    let hw = h * w;
    let q_out = 9 * d_s;
    let need_px = dpx_b.is_some();
    let need_py = dpy_b.is_some();
    for ki in 0..k {
        let m0 = ki * 9;
        let grad_q = &grad_b[ki * q_out..(ki + 1) * q_out];
        let mut taps = [BilinearTap {
            p00: 0,
            p01: 0,
            p10: 0,
            p11: 0,
            wx0: 0.0,
            wx1: 0.0,
            wy0: 0.0,
            wy1: 0.0,
            in_x: false,
            in_y: false,
        }; 9];
        for pi in 0..9 {
            taps[pi] = decode_bilinear_tap(px_b[m0 + pi], py_b[m0 + pi], h, w, stride);
        }
        if let Some(df) = df_b.as_deref_mut() {
            for ci in 0..d_s {
                let df_c = &mut df[ci * hw..(ci + 1) * hw];
                let g_c = &grad_q[ci * 9..(ci + 1) * 9];
                for (&g, &t) in g_c.iter().zip(&taps) {
                    df_c[t.p00] += g * (t.wy0 * t.wx0);
                    df_c[t.p01] += g * (t.wy0 * t.wx1);
                    df_c[t.p10] += g * (t.wy1 * t.wx0);
                    df_c[t.p11] += g * (t.wy1 * t.wx1);
                }
            }
        }
        if (need_px || need_py)
            && let Some(fb) = feat_b
        {
            for (pi, &t) in taps.iter().enumerate() {
                let do_x = need_px && t.in_x;
                let do_y = need_py && t.in_y;
                let mut acc_x = 0.0f32;
                let mut acc_y = 0.0f32;
                if do_x || do_y {
                    for ci in 0..d_s {
                        let g = grad_q[ci * 9 + pi];
                        let fc = ci * hw;
                        let (f00, f01, f10, f11) =
                            (fb[fc + t.p00], fb[fc + t.p01], fb[fc + t.p10], fb[fc + t.p11]);
                        if do_x {
                            acc_x = g.mul_add(t.wy0 * (f01 - f00) + t.wy1 * (f11 - f10), acc_x);
                        }
                        if do_y {
                            acc_y = g.mul_add(t.wx0 * (f10 - f00) + t.wx1 * (f11 - f01), acc_y);
                        }
                    }
                }
                if let Some(dpx) = dpx_b.as_deref_mut() {
                    dpx[m0 + pi] = if t.in_x { acc_x / stride } else { 0.0 };
                }
                if let Some(dpy) = dpy_b.as_deref_mut() {
                    dpy[m0 + pi] = if t.in_y { acc_y / stride } else { 0.0 };
                }
            }
        }
    }
}

/// Forward CPU bilinear 9-point sampling: returns `(output_f32, [feat_gen, px_gen, py_gen])`
/// where generations are captured under the exact read guard that produced `output_f32`.
#[allow(clippy::too_many_arguments)]
pub(super) fn cpu_sample_9pt_fwd(
    feat: &Tensor,
    px: &Tensor,
    py: &Tensor,
    [b, d_s, h_l, w_l]: [usize; 4],
    k: usize,
    stride_f: f32,
    [feat_elems, coord_elems, out_elems]: [usize; 3],
) -> CoreResult<(Vec<f32>, [u64; 3])> {
    const OP: &str = "sample_9pt_level";
    let q_out = 9 * d_s;
    let total_q = b * k;
    let mut out_vec = folo_core::cpu::take_buffer(out_elems);

    let run_serial = |dst: &mut [f32]| -> CoreResult<[u64; 3]> {
        let mut f_tmp = PreparedInput::prealloc_scratch(feat, feat_elems);
        let mut px_tmp = PreparedInput::prealloc_scratch(px, coord_elems);
        let mut py_tmp = PreparedInput::prealloc_scratch(py, coord_elems);
        try_with_views_bounded(OP, &[feat, px, py], |views| {
            let gens = [
                feat.storage_write_generation(),
                px.storage_write_generation(),
                py.storage_write_generation(),
            ];
            let fs = PreparedInput::as_serial_slice(&views[0], &mut f_tmp, feat_elems, OP)?;
            let pxs = PreparedInput::as_serial_slice(&views[1], &mut px_tmp, coord_elems, OP)?;
            let pys = PreparedInput::as_serial_slice(&views[2], &mut py_tmp, coord_elems, OP)?;
            cpu_sample_9pt_fwd_range(fs, pxs, pys, [d_s, h_l, w_l], k, stride_f, 0, dst);
            Ok(gens)
        })
    };

    if !(cfg!(not(target_arch = "wasm32")) && out_elems >= PAR_ELEMS_THRESHOLD && total_q > 1) {
        let gens = run_serial(&mut out_vec)?;
        return Ok((out_vec, gens));
    }

    // Prepare F16 / non-contiguous inputs serially under ONE deduplicated guard and drop all guards
    // before entering Rayon. Contiguous F32 inputs stay zero-copy and are read task-locally.
    let f_scratch = PreparedInput::prealloc_scratch(feat, feat_elems);
    let px_scratch = PreparedInput::prealloc_scratch(px, coord_elems);
    let py_scratch = PreparedInput::prealloc_scratch(py, coord_elems);
    let (preps, gens) = try_with_views_bounded(OP, &[feat, px, py], |views| {
        let gens =
            [feat.storage_write_generation(), px.storage_write_generation(), py.storage_write_generation()];
        let p0 = PreparedInput::prepare(&views[0], f_scratch, feat_elems, OP)?;
        let p1 = PreparedInput::prepare(&views[1], px_scratch, coord_elems, OP)?;
        let p2 = PreparedInput::prepare(&views[2], py_scratch, coord_elems, OP)?;
        Ok(([p0, p1, p2], gens))
    })?;

    let all_ts = [feat, px, py];
    let mut borrowed_ts: Vec<&Tensor> = Vec::with_capacity(3);
    let mut borrowed_gens: Vec<u64> = Vec::with_capacity(3);
    let mut borrowed_slot: [Option<usize>; 3] = [None; 3];
    for i in 0..3 {
        if matches!(preps[i], PreparedInput::Borrowed(_)) {
            borrowed_slot[i] = Some(borrowed_ts.len());
            borrowed_ts.push(all_ts[i]);
            borrowed_gens.push(gens[i]);
        }
    }

    let target_tasks = (rayon::current_num_threads().max(1) * 2).min(total_q);
    let min_q = (16_384 / q_out.max(1)).max(1);
    let q_per_task = total_q.div_ceil(target_tasks).max(min_q).min(total_q.div_ceil(2)).max(1);
    let ok = AtomicBool::new(true);
    let err: Mutex<Option<CoreError>> = Mutex::new(None);

    out_vec.par_chunks_mut(q_per_task * q_out).enumerate().for_each(|(ti, out_chunk)| {
        if !ok.load(Ordering::Relaxed) {
            return;
        }
        let bk0 = ti * q_per_task;
        if borrowed_ts.is_empty() {
            let PreparedInput::Owned(ref fs) = preps[0] else { unreachable!() };
            let PreparedInput::Owned(ref pxs) = preps[1] else { unreachable!() };
            let PreparedInput::Owned(ref pys) = preps[2] else { unreachable!() };
            cpu_sample_9pt_fwd_range(fs, pxs, pys, [d_s, h_l, w_l], k, stride_f, bk0, out_chunk);
            return;
        }
        let done = Tensor::try_with_views(&borrowed_ts, |views| {
            for (bi, t) in borrowed_ts.iter().enumerate() {
                if t.storage_write_generation() != borrowed_gens[bi] {
                    return false;
                }
            }
            let resolve = |i: usize| -> CoreResult<&[f32]> {
                match &preps[i] {
                    PreparedInput::Owned(v) => Ok(v.as_slice()),
                    PreparedInput::Borrowed(r) => {
                        borrowed_f32_slice(&views[borrowed_slot[i].unwrap()], r, OP)
                    }
                }
            };
            let (fs, pxs, pys) = match (resolve(0), resolve(1), resolve(2)) {
                (Ok(f), Ok(pxs), Ok(pys)) => (f, pxs, pys),
                (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                    let mut slot = err.lock().unwrap_or_else(|p| p.into_inner());
                    if slot.is_none() {
                        *slot = Some(e);
                    }
                    return false;
                }
            };
            cpu_sample_9pt_fwd_range(fs, pxs, pys, [d_s, h_l, w_l], k, stride_f, bk0, out_chunk);
            true
        })
        .unwrap_or(false);
        if !done {
            ok.store(false, Ordering::Relaxed);
        }
    });

    if let Some(e) = err.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(e);
    }
    let gens_ok =
        borrowed_ts.iter().enumerate().all(|(i, t)| t.storage_write_generation() == borrowed_gens[i]);
    if ok.load(Ordering::Acquire) && gens_ok {
        Ok((out_vec, gens))
    } else {
        let final_gens = run_serial(&mut out_vec)?;
        Ok((out_vec, final_gens))
    }
}

/// Backward CPU bilinear 9-point sampling: verifies saved input generations under every read guard
/// (rejecting post-forward saved mutations with `ModifiedInPlace`), permits tear-free upstream-only
/// retries, converts `F16` / strided views serially without Rayon, and bounds contention retries.
#[allow(clippy::too_many_arguments)]
pub(super) fn cpu_sample_9pt_bwd(
    op_node: &'static str,
    op_bwd: &'static str,
    g: &Tensor,
    px_saved: &Tensor,
    py_saved: &Tensor,
    feat_saved: Option<&Tensor>,
    [feat_gen, px_gen, py_gen]: [u64; 3],
    [b, d_s, h_l, w_l]: [usize; 4],
    k: usize,
    stride_f: f32,
    [feat_elems, coord_elems, out_elems]: [usize; 3],
    feat_dt: DType,
    [need_feat, need_px, need_py]: [bool; 3],
) -> CoreResult<Vec<Option<Tensor>>> {
    let hw = h_l * w_l;
    let m = k * 9;
    let q_out = 9 * d_s;

    let check_saved_gens = || -> CoreResult<()> {
        let cur_px = px_saved.storage_write_generation();
        if cur_px != px_gen {
            return Err(CoreError::ModifiedInPlace { op: op_node, recorded: px_gen, current: cur_px });
        }
        let cur_py = py_saved.storage_write_generation();
        if cur_py != py_gen {
            return Err(CoreError::ModifiedInPlace { op: op_node, recorded: py_gen, current: cur_py });
        }
        if let Some(fs) = feat_saved {
            let cur_f = fs.storage_write_generation();
            if cur_f != feat_gen {
                return Err(CoreError::ModifiedInPlace { op: op_node, recorded: feat_gen, current: cur_f });
            }
        }
        Ok(())
    };

    if out_elems == 0 {
        check_saved_gens()?;
        // Use `vec![0.0; n]` + `Tensor::from_vec` instead of `Tensor::zeros` so `alloc_filled`
        // cannot enter Rayon `par_chunks_mut` inside core autograd's `no_grad` guard.
        let df = need_feat
            .then(|| {
                if feat_dt == DType::F32 {
                    Tensor::from_vec(vec![0.0f32; feat_elems], [b, d_s, h_l, w_l])
                } else {
                    Tensor::from_vec(vec![f16::from_f32(0.0); feat_elems], [b, d_s, h_l, w_l])
                }
            })
            .transpose()?;
        let dpx = need_px.then(|| Tensor::from_vec(vec![0.0f32; coord_elems], [b, m])).transpose()?;
        let dpy = need_py.then(|| Tensor::from_vec(vec![0.0f32; coord_elems], [b, m])).transpose()?;
        return Ok(vec![df, dpx, dpy]);
    }

    let mut df_vec = if need_feat { vec![0.0f32; feat_elems] } else { Vec::new() };
    let mut dpx_vec = if need_px { vec![0.0f32; coord_elems] } else { Vec::new() };
    let mut dpy_vec = if need_py { vec![0.0f32; coord_elems] } else { Vec::new() };
    let batch_feat = d_s * hw;
    let batch_grad = k * q_out;

    let mut lock_list: Vec<&Tensor> = Vec::with_capacity(4);
    lock_list.push(px_saved);
    lock_list.push(py_saved);
    lock_list.push(g);
    if let Some(f_t) = feat_saved {
        lock_list.push(f_t);
    }

    let run_bwd_serial = |df_v: &mut [f32], dpx_v: &mut [f32], dpy_v: &mut [f32]| -> CoreResult<()> {
        let mut px_tmp = PreparedInput::prealloc_scratch(px_saved, coord_elems);
        let mut py_tmp = PreparedInput::prealloc_scratch(py_saved, coord_elems);
        let mut g_tmp = PreparedInput::prealloc_scratch(g, out_elems);
        let mut f_tmp = feat_saved.and_then(|f_t| PreparedInput::prealloc_scratch(f_t, feat_elems));
        try_with_views_bounded(op_bwd, &lock_list, |views| {
            check_saved_gens()?;
            let pxs = PreparedInput::as_serial_slice(&views[0], &mut px_tmp, coord_elems, op_bwd)?;
            let pys = PreparedInput::as_serial_slice(&views[1], &mut py_tmp, coord_elems, op_bwd)?;
            let gs = PreparedInput::as_serial_slice(&views[2], &mut g_tmp, out_elems, op_bwd)?;
            let fs = feat_saved
                .map(|_| PreparedInput::as_serial_slice(&views[3], &mut f_tmp, feat_elems, op_bwd))
                .transpose()?;
            for bi in 0..b {
                let dfc = need_feat.then(|| &mut df_v[bi * batch_feat..(bi + 1) * batch_feat]);
                let dpxc = need_px.then(|| &mut dpx_v[bi * m..(bi + 1) * m]);
                let dpyc = need_py.then(|| &mut dpy_v[bi * m..(bi + 1) * m]);
                cpu_sample_9pt_bwd_batch(
                    fs.map(|s| &s[bi * batch_feat..(bi + 1) * batch_feat]),
                    &pxs[bi * m..(bi + 1) * m],
                    &pys[bi * m..(bi + 1) * m],
                    &gs[bi * batch_grad..(bi + 1) * batch_grad],
                    dfc,
                    dpxc,
                    dpyc,
                    [d_s, h_l, w_l],
                    k,
                    stride_f,
                );
            }
            Ok(())
        })
    };

    // Core autograd wraps backward callbacks in thread-local `no_grad()`. Avoid nested Rayon joins
    // when already executing on a Rayon worker so queued unrelated sibling tasks cannot inherit
    // `no_grad()`, while preserving full parallel backward for callers outside Rayon.
    if cfg!(not(target_arch = "wasm32"))
        && out_elems >= PAR_ELEMS_THRESHOLD
        && b > 1
        && rayon::current_thread_index().is_none()
    {
        let px_s = PreparedInput::prealloc_scratch(px_saved, coord_elems);
        let py_s = PreparedInput::prealloc_scratch(py_saved, coord_elems);
        let g_s = PreparedInput::prealloc_scratch(g, out_elems);
        let f_s = feat_saved.and_then(|f_t| PreparedInput::prealloc_scratch(f_t, feat_elems));
        let (preps, g_gen) = try_with_views_bounded(op_bwd, &lock_list, |views| {
            check_saved_gens()?;
            let g_gen = g.storage_write_generation();
            let mut ps = Vec::with_capacity(lock_list.len());
            ps.push(PreparedInput::prepare(&views[0], px_s, coord_elems, op_bwd)?);
            ps.push(PreparedInput::prepare(&views[1], py_s, coord_elems, op_bwd)?);
            ps.push(PreparedInput::prepare(&views[2], g_s, out_elems, op_bwd)?);
            if feat_saved.is_some() {
                ps.push(PreparedInput::prepare(&views[3], f_s, feat_elems, op_bwd)?);
            }
            Ok((ps, g_gen))
        })?;

        let mut borrowed_ts: Vec<&Tensor> = Vec::with_capacity(4);
        let mut borrowed_slot: [Option<usize>; 4] = [None; 4];
        for i in 0..lock_list.len() {
            if matches!(preps[i], PreparedInput::Borrowed(_)) {
                borrowed_slot[i] = Some(borrowed_ts.len());
                borrowed_ts.push(lock_list[i]);
            }
        }
        let g_borrowed = borrowed_slot[2].is_some();

        let ok = AtomicBool::new(true);
        let err: Mutex<Option<CoreError>> = Mutex::new(None);
        {
            let df_chunks: Vec<Option<&mut [f32]>> = if need_feat {
                df_vec.chunks_mut(batch_feat).map(Some).collect()
            } else {
                (0..b).map(|_| None).collect()
            };
            let dpx_chunks: Vec<Option<&mut [f32]>> = if need_px {
                dpx_vec.chunks_mut(m).map(Some).collect()
            } else {
                (0..b).map(|_| None).collect()
            };
            let dpy_chunks: Vec<Option<&mut [f32]>> = if need_py {
                dpy_vec.chunks_mut(m).map(Some).collect()
            } else {
                (0..b).map(|_| None).collect()
            };
            df_chunks.into_par_iter().zip(dpx_chunks).zip(dpy_chunks).enumerate().for_each(
                |(bi, ((dfc, dpxc), dpyc))| {
                    if !ok.load(Ordering::Relaxed) {
                        return;
                    }
                    let record_err = |e: CoreError| {
                        let mut slot = err.lock().unwrap_or_else(|p| p.into_inner());
                        if slot.is_none() {
                            *slot = Some(e);
                        }
                    };
                    if borrowed_ts.is_empty() {
                        if let Err(e) = check_saved_gens() {
                            record_err(e);
                            ok.store(false, Ordering::Relaxed);
                            return;
                        }
                        let PreparedInput::Owned(ref pxs) = preps[0] else { unreachable!() };
                        let PreparedInput::Owned(ref pys) = preps[1] else { unreachable!() };
                        let PreparedInput::Owned(ref gs) = preps[2] else { unreachable!() };
                        let fs = feat_saved.map(|_| match &preps[3] {
                            PreparedInput::Owned(v) => v.as_slice(),
                            PreparedInput::Borrowed(_) => unreachable!(),
                        });
                        cpu_sample_9pt_bwd_batch(
                            fs.map(|s| &s[bi * batch_feat..(bi + 1) * batch_feat]),
                            &pxs[bi * m..(bi + 1) * m],
                            &pys[bi * m..(bi + 1) * m],
                            &gs[bi * batch_grad..(bi + 1) * batch_grad],
                            dfc,
                            dpxc,
                            dpyc,
                            [d_s, h_l, w_l],
                            k,
                            stride_f,
                        );
                        return;
                    }
                    let done = Tensor::try_with_views(&borrowed_ts, |views| {
                        if let Err(e) = check_saved_gens() {
                            record_err(e);
                            return false;
                        }
                        if g_borrowed && g.storage_write_generation() != g_gen {
                            return false;
                        }
                        let resolve = |i: usize| -> CoreResult<&[f32]> {
                            match &preps[i] {
                                PreparedInput::Owned(v) => Ok(v.as_slice()),
                                PreparedInput::Borrowed(r) => {
                                    borrowed_f32_slice(&views[borrowed_slot[i].unwrap()], r, op_bwd)
                                }
                            }
                        };
                        let (pxs, pys, gs, fs) = match (
                            resolve(0),
                            resolve(1),
                            resolve(2),
                            feat_saved.map(|_| resolve(3)).transpose(),
                        ) {
                            (Ok(px), Ok(py), Ok(gv), Ok(fv)) => (px, py, gv, fv),
                            (Err(e), _, _, _) | (_, Err(e), _, _) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
                                record_err(e);
                                return false;
                            }
                        };
                        cpu_sample_9pt_bwd_batch(
                            fs.map(|s| &s[bi * batch_feat..(bi + 1) * batch_feat]),
                            &pxs[bi * m..(bi + 1) * m],
                            &pys[bi * m..(bi + 1) * m],
                            &gs[bi * batch_grad..(bi + 1) * batch_grad],
                            dfc,
                            dpxc,
                            dpyc,
                            [d_s, h_l, w_l],
                            k,
                            stride_f,
                        );
                        true
                    })
                    .unwrap_or(false);
                    if !done {
                        ok.store(false, Ordering::Relaxed);
                    }
                },
            );
        }
        if let Some(e) = err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(e);
        }
        check_saved_gens()?;
        let g_ok = !g_borrowed || g.storage_write_generation() == g_gen;
        if !(ok.load(Ordering::Acquire) && g_ok) {
            // Upstream-only mutation or transient contention while saved inputs remain intact:
            // zero accumulated buffers before tear-free serial fallback so partial batches never double-count.
            df_vec.fill(0.0);
            dpx_vec.fill(0.0);
            dpy_vec.fill(0.0);
            run_bwd_serial(&mut df_vec, &mut dpx_vec, &mut dpy_vec)?;
        }
    } else {
        run_bwd_serial(&mut df_vec, &mut dpx_vec, &mut dpy_vec)?;
    }

    let d_feat = need_feat
        .then(|| {
            if feat_dt == DType::F32 {
                Tensor::from_vec(df_vec, [b, d_s, h_l, w_l])
            } else {
                // Serial conversion avoids entering Rayon for large F16 gradients.
                let df16: Vec<f16> = df_vec.into_iter().map(f16::from_f32).collect();
                Tensor::from_vec(df16, [b, d_s, h_l, w_l])
            }
        })
        .transpose()?;
    let d_px = need_px.then(|| Tensor::from_vec(dpx_vec, [b, m])).transpose()?;
    let d_py = need_py.then(|| Tensor::from_vec(dpy_vec, [b, m])).transpose()?;
    Ok(vec![d_feat, d_px, d_py])
}
