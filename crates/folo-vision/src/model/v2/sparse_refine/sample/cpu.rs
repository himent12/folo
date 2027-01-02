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

fn checked_cpu_storage<'a>(v: &View<'a>, op: &'static str) -> CoreResult<&'a CpuStorage> {
    let cpu = v.storage.as_cpu(op)?;
    if !v.layout.fits(cpu.len()) {
        return Err(CoreError::InvalidShape {
            op,
            shape: v.layout.shape().clone(),
            msg: "view exceeds storage bounds".into(),
        });
    }
    Ok(cpu)
}

/// Serial, zero-Rayon gather of an `F32` or `F16` CPU view (contiguous or strided) into `dst`.
fn gather_cpu_f32_into(v: &View<'_>, dst: &mut [f32], op: &'static str) -> CoreResult<()> {
    let cpu = checked_cpu_storage(v, op)?;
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
    let (dims, strides, off) = (v.layout.dims(), v.layout.strides(), v.layout.offset());
    match (cpu, v.layout.contiguous_range()) {
        (CpuStorage::F32(src), Some(r)) => dst.copy_from_slice(&src[r]),
        (CpuStorage::F32(src), None) => copy_strided_to_f32(src, dims, strides, off, dst, |x| x),
        (CpuStorage::F16(src), Some(r)) => {
            for (d, &s) in dst.iter_mut().zip(&src[r]) {
                *d = s.to_f32();
            }
        }
        (CpuStorage::F16(src), None) => copy_strided_to_f32(src, dims, strides, off, dst, f16::to_f32),
        (other, _) => return Err(CoreError::UnsupportedDType { op, dtype: other.dtype() }),
    }
    Ok(())
}

/// Either a zero-copy contiguous `F32` view range (verified under per-task locks) or an owned serial
/// snapshot gathered under the initial deduplicated read guard (used for `F16` / non-contiguous views).
enum PreparedInput {
    Borrowed(Range<usize>),
    Owned(Vec<f32>),
}

impl PreparedInput {
    fn prealloc_scratch(t: &Tensor, elems: usize) -> Option<Vec<f32>> {
        (!(t.dtype() == DType::F32 && t.layout().contiguous_range().is_some())).then(|| vec![0.0f32; elems])
    }

    fn prepare(v: &View<'_>, scratch: Option<Vec<f32>>, elems: usize, op: &'static str) -> CoreResult<Self> {
        if matches!(checked_cpu_storage(v, op)?, CpuStorage::F32(_))
            && let Some(range) = v.layout.contiguous_range().filter(|r| r.len() == elems)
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
        if let CpuStorage::F32(src) = checked_cpu_storage(v, op)?
            && let Some(range) = v.layout.contiguous_range().filter(|r| r.len() == elems)
        {
            return Ok(&src[range]);
        }
        let buf = scratch.get_or_insert_with(|| vec![0.0f32; elems]);
        gather_cpu_f32_into(v, buf, op)?;
        Ok(buf.as_slice())
    }

    fn resolve<'a>(
        &'a self,
        slot: Option<usize>,
        views: &[View<'a>],
        op: &'static str,
    ) -> CoreResult<&'a [f32]> {
        match self {
            Self::Owned(v) => Ok(v.as_slice()),
            Self::Borrowed(r) => {
                let v = &views[slot.unwrap()];
                let data = v.storage.as_cpu(op)?.as_f32(op)?;
                data.get(r.clone()).ok_or_else(|| CoreError::InvalidShape {
                    op,
                    shape: v.layout.shape().clone(),
                    msg: "view exceeds storage bounds".into(),
                })
            }
        }
    }

    fn owned_slice(&self) -> &[f32] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Borrowed(_) => unreachable!(),
        }
    }
}

fn collect_borrowed<'a, const N: usize>(
    ts: &[&'a Tensor],
    preps: &[PreparedInput],
) -> (Vec<&'a Tensor>, [Option<usize>; N]) {
    let mut borrowed = Vec::with_capacity(ts.len());
    let mut slots = [None; N];
    for (i, &t) in ts.iter().enumerate() {
        if matches!(preps[i], PreparedInput::Borrowed(_)) {
            slots[i] = Some(borrowed.len());
            borrowed.push(t);
        }
    }
    (borrowed, slots)
}

fn record_first_err(err: &Mutex<Option<CoreError>>, e: CoreError) {
    let mut slot = err.lock().unwrap_or_else(|p| p.into_inner());
    if slot.is_none() {
        *slot = Some(e);
    }
}

fn opt_chunks(buf: &mut [f32], need: bool, chunk: usize, b: usize) -> Vec<Option<&mut [f32]>> {
    if need { buf.chunks_mut(chunk).map(Some).collect() } else { (0..b).map(|_| None).collect() }
}

fn check_gen(t: &Tensor, recorded: u64, op: &'static str) -> CoreResult<()> {
    let current = t.storage_write_generation();
    if current != recorded {
        return Err(CoreError::ModifiedInPlace { op, recorded, current });
    }
    Ok(())
}

fn feat_grad_tensor(df_vec: Vec<f32>, feat_dt: DType, shape: [usize; 4]) -> CoreResult<Tensor> {
    if feat_dt == DType::F32 {
        Tensor::from_vec(df_vec, shape)
    } else {
        // Serial conversion avoids entering Rayon for large F16 gradients.
        Tensor::from_vec(df_vec.into_iter().map(f16::from_f32).collect::<Vec<_>>(), shape)
    }
}

#[derive(Clone, Copy, Default)]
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
        let mut taps = [BilinearTap::default(); 9];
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
        let mut taps = [BilinearTap::default(); 9];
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
    let all_ts = [feat, px, py];
    let elems = [feat_elems, coord_elems, coord_elems];
    let scratches = [0, 1, 2].map(|i| PreparedInput::prealloc_scratch(all_ts[i], elems[i]));
    let (preps, gens) = try_with_views_bounded(OP, &all_ts, |views| {
        let gens = all_ts.map(Tensor::storage_write_generation);
        let [s0, s1, s2] = scratches;
        Ok((
            [
                PreparedInput::prepare(&views[0], s0, feat_elems, OP)?,
                PreparedInput::prepare(&views[1], s1, coord_elems, OP)?,
                PreparedInput::prepare(&views[2], s2, coord_elems, OP)?,
            ],
            gens,
        ))
    })?;

    let (borrowed_ts, borrowed_slot) = collect_borrowed::<3>(&all_ts, &preps);
    let borrowed_gens: Vec<u64> = (0..3).filter(|&i| borrowed_slot[i].is_some()).map(|i| gens[i]).collect();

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
            cpu_sample_9pt_fwd_range(
                preps[0].owned_slice(),
                preps[1].owned_slice(),
                preps[2].owned_slice(),
                [d_s, h_l, w_l],
                k,
                stride_f,
                bk0,
                out_chunk,
            );
            return;
        }
        let done = Tensor::try_with_views(&borrowed_ts, |views| {
            if borrowed_ts.iter().zip(&borrowed_gens).any(|(t, &g)| t.storage_write_generation() != g) {
                return false;
            }
            let r = |i: usize| preps[i].resolve(borrowed_slot[i], views, OP);
            match (r(0), r(1), r(2)) {
                (Ok(fs), Ok(pxs), Ok(pys)) => {
                    cpu_sample_9pt_fwd_range(fs, pxs, pys, [d_s, h_l, w_l], k, stride_f, bk0, out_chunk);
                    true
                }
                (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                    record_first_err(&err, e);
                    false
                }
            }
        })
        .unwrap_or(false);
        if !done {
            ok.store(false, Ordering::Relaxed);
        }
    });

    if let Some(e) = err.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(e);
    }
    let gens_ok = borrowed_ts.iter().zip(&borrowed_gens).all(|(t, &g)| t.storage_write_generation() == g);
    if ok.load(Ordering::Acquire) && gens_ok {
        Ok((out_vec, gens))
    } else {
        let g = run_serial(&mut out_vec)?;
        Ok((out_vec, g))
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
    let (hw, m, q_out) = (h_l * w_l, k * 9, 9 * d_s);

    let check_saved_gens = || -> CoreResult<()> {
        check_gen(px_saved, px_gen, op_node)?;
        check_gen(py_saved, py_gen, op_node)?;
        if let Some(fs) = feat_saved {
            check_gen(fs, feat_gen, op_node)?;
        }
        Ok(())
    };

    if out_elems == 0 {
        check_saved_gens()?;
        // Use `vec![0.0; n]` + `Tensor::from_vec` instead of `Tensor::zeros` so `alloc_filled`
        // cannot enter Rayon `par_chunks_mut` inside core autograd's `no_grad` guard.
        let df = need_feat
            .then(|| feat_grad_tensor(vec![0.0f32; feat_elems], feat_dt, [b, d_s, h_l, w_l]))
            .transpose()?;
        let dpx = need_px.then(|| Tensor::from_vec(vec![0.0f32; coord_elems], [b, m])).transpose()?;
        let dpy = need_py.then(|| Tensor::from_vec(vec![0.0f32; coord_elems], [b, m])).transpose()?;
        return Ok(vec![df, dpx, dpy]);
    }

    let mut df_vec = if need_feat { vec![0.0f32; feat_elems] } else { Vec::new() };
    let mut dpx_vec = if need_px { vec![0.0f32; coord_elems] } else { Vec::new() };
    let mut dpy_vec = if need_py { vec![0.0f32; coord_elems] } else { Vec::new() };
    let (batch_feat, batch_grad) = (d_s * hw, k * q_out);

    let mut lock_list: Vec<&Tensor> = Vec::with_capacity(4);
    lock_list.extend([px_saved, py_saved, g]);
    if let Some(f_t) = feat_saved {
        lock_list.push(f_t);
    }

    let run_batch = |bi: usize,
                     pxs: &[f32],
                     pys: &[f32],
                     gs: &[f32],
                     fs: Option<&[f32]>,
                     dfc: Option<&mut [f32]>,
                     dpxc: Option<&mut [f32]>,
                     dpyc: Option<&mut [f32]>| {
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
    };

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
                run_batch(
                    bi,
                    pxs,
                    pys,
                    gs,
                    fs,
                    need_feat.then(|| &mut df_v[bi * batch_feat..(bi + 1) * batch_feat]),
                    need_px.then(|| &mut dpx_v[bi * m..(bi + 1) * m]),
                    need_py.then(|| &mut dpy_v[bi * m..(bi + 1) * m]),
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

        let (borrowed_ts, borrowed_slot) = collect_borrowed::<4>(&lock_list, &preps);
        let g_borrowed = borrowed_slot[2].is_some();
        let ok = AtomicBool::new(true);
        let err: Mutex<Option<CoreError>> = Mutex::new(None);
        {
            let df_chunks = opt_chunks(&mut df_vec, need_feat, batch_feat, b);
            let dpx_chunks = opt_chunks(&mut dpx_vec, need_px, m, b);
            let dpy_chunks = opt_chunks(&mut dpy_vec, need_py, m, b);
            df_chunks.into_par_iter().zip(dpx_chunks).zip(dpy_chunks).enumerate().for_each(
                |(bi, ((dfc, dpxc), dpyc))| {
                    if !ok.load(Ordering::Relaxed) {
                        return;
                    }
                    if borrowed_ts.is_empty() {
                        if let Err(e) = check_saved_gens() {
                            record_first_err(&err, e);
                            ok.store(false, Ordering::Relaxed);
                            return;
                        }
                        run_batch(
                            bi,
                            preps[0].owned_slice(),
                            preps[1].owned_slice(),
                            preps[2].owned_slice(),
                            feat_saved.map(|_| preps[3].owned_slice()),
                            dfc,
                            dpxc,
                            dpyc,
                        );
                        return;
                    }
                    let done = Tensor::try_with_views(&borrowed_ts, |views| {
                        if let Err(e) = check_saved_gens() {
                            record_first_err(&err, e);
                            return false;
                        }
                        if g_borrowed && g.storage_write_generation() != g_gen {
                            return false;
                        }
                        let r = |i: usize| preps[i].resolve(borrowed_slot[i], views, op_bwd);
                        match (r(0), r(1), r(2), feat_saved.map(|_| r(3)).transpose()) {
                            (Ok(px), Ok(py), Ok(gv), Ok(fv)) => {
                                run_batch(bi, px, py, gv, fv, dfc, dpxc, dpyc);
                                true
                            }
                            (Err(e), _, _, _) | (_, Err(e), _, _) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
                                record_first_err(&err, e);
                                false
                            }
                        }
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
            df_vec.fill(0.0);
            dpx_vec.fill(0.0);
            dpy_vec.fill(0.0);
            run_bwd_serial(&mut df_vec, &mut dpx_vec, &mut dpy_vec)?;
        }
    } else {
        run_bwd_serial(&mut df_vec, &mut dpx_vec, &mut dpy_vec)?;
    }

    let d_feat = need_feat.then(|| feat_grad_tensor(df_vec, feat_dt, [b, d_s, h_l, w_l])).transpose()?;
    let d_px = need_px.then(|| Tensor::from_vec(dpx_vec, [b, m])).transpose()?;
    let d_py = need_py.then(|| Tensor::from_vec(dpy_vec, [b, m])).transpose()?;
    Ok(vec![d_feat, d_px, d_py])
}
