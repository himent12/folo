//! Differentiable top-K DFL box decoding, 9-point multi-scale bilinear feature sampling,
//! query geometry embeddings, and pairwise geometric relation features for [`super::SparseQueryRefiner`].

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::backend::View;
use folo_core::{DType, Error as CoreError, Tensor, is_grad_enabled, no_grad};
use folo_nn::Result;
use rayon::prelude::*;

const PAR_ELEMS_THRESHOLD: usize = 32_768;

/// Deadlock-free multi-storage read acquisition: acquires every distinct storage cell via
/// non-blocking [`Tensor::try_with_views`], dropping any partial read guards and yielding on
/// contention so concurrent multi-tensor writers (e.g., reverse-order `Tensor::scale_many_`)
/// can never AB-BA deadlock. Never enter Rayon or re-entrant tensor ops inside `f`.
fn with_views_deadlock_free<R>(ts: &[&Tensor], f: impl FnOnce(&[View<'_>]) -> R) -> R {
    let mut f = Some(f);
    loop {
        if let Some(res) = Tensor::try_with_views(ts, |views| (f.take().unwrap())(views)) {
            return res;
        }
        std::thread::yield_now();
    }
}

fn cpu_f32_contiguous(t: &Tensor) -> folo_core::Result<Tensor> {
    let t = if t.dtype() == DType::F32 { t.detach() } else { t.detach().to_dtype(DType::F32)? };
    if t.is_contiguous() { Ok(t) } else { t.contiguous() }
}

fn view_f32_slice<'a>(v: &View<'a>, op: &'static str) -> folo_core::Result<&'a [f32]> {
    let data = v.storage.as_cpu(op)?.as_f32(op)?;
    let range = v.layout.contiguous_range().ok_or_else(|| CoreError::InvalidShape {
        op,
        shape: v.layout.shape().clone(),
        msg: "expected contiguous view".into(),
    })?;
    data.get(range).ok_or_else(|| CoreError::InvalidShape {
        op,
        shape: v.layout.shape().clone(),
        msg: "view exceeds storage bounds".into(),
    })
}

/// Decoded top-K boxes in input-pixel coordinates (all `[B, K]` in `F32`, differentiable w.r.t. `box_raw`).
pub(super) struct TopkBoxes {
    pub x1: Tensor,
    pub y1: Tensor,
    pub x2: Tensor,
    pub y2: Tensor,
    pub cx: Tensor,
    pub cy: Tensor,
    pub bw: Tensor,
    pub bh: Tensor,
}

/// Build the `[3, A]` row-major anchor table `[ax_px..., ay_px..., stride_px...]` for the three pyramid levels.
pub(super) fn build_anchor_table(level_hw: [(usize, usize); 3], strides: [u32; 3]) -> Vec<f32> {
    let total: usize = level_hw.iter().map(|&(h, w)| h * w).sum();
    let mut out = vec![0.0f32; 3 * total];
    let mut off = 0usize;
    for (&(h, w), &s) in level_hw.iter().zip(&strides) {
        let sf = s as f32;
        for y in 0..h {
            let ay = (y as f32 + 0.5) * sf;
            for x in 0..w {
                out[off] = (x as f32 + 0.5) * sf;
                out[total + off] = ay;
                out[2 * total + off] = sf;
                off += 1;
            }
        }
    }
    out
}

/// Differentiably decode top-K DFL box logits (`[B, 4·reg_max, K]`, `F32`) into clamped input-pixel boxes,
/// applying the differentiable equivalent of [`crate::boxes::Xyxy::remove_dfl_margin`] when `dfl_margin > 0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_topk_boxes(
    topk_box_raw: &Tensor,
    anchors_tbl: &Tensor,
    idx_u32: &Tensor,
    bins: &Tensor,
    reg_max: usize,
    dfl_margin: u32,
    img_h: f32,
    img_w: f32,
) -> Result<TopkBoxes> {
    let (b, _, k) = topk_box_raw.dims3()?;
    let dist = topk_box_raw.reshape([b, 4, reg_max, k])?.softmax(2)?.mul(bins)?.sum(2, false)?;
    let flat_idx = idx_u32.reshape([b * k])?;
    let a_sel = anchors_tbl.index_select(1, &flat_idx)?.reshape([3, b, k])?;
    let ax = a_sel.narrow(0, 0, 1)?.reshape([b, k])?;
    let ay = a_sel.narrow(0, 1, 1)?.reshape([b, k])?;
    let st = a_sel.narrow(0, 2, 1)?.reshape([b, k])?;

    let dl = dist.narrow(1, 0, 1)?.reshape([b, k])?.mul(&st)?;
    let dt = dist.narrow(1, 1, 1)?.reshape([b, k])?.mul(&st)?;
    let dr = dist.narrow(1, 2, 1)?.reshape([b, k])?.mul(&st)?;
    let db = dist.narrow(1, 3, 1)?.reshape([b, k])?.mul(&st)?;

    let mut x1_raw = ax.sub(&dl)?;
    let mut y1_raw = ay.sub(&dt)?;
    let mut x2_raw = ax.add(&dr)?;
    let mut y2_raw = ay.add(&db)?;
    if dfl_margin > 0 {
        let mf = dfl_margin as f32;
        let dx = x2_raw.sub(&x1_raw)?.relu()?.sub_scalar(0.5)?.mul_scalar(0.5)?.clamp(0.0, mf)?;
        let dy = y2_raw.sub(&y1_raw)?.relu()?.sub_scalar(0.5)?.mul_scalar(0.5)?.clamp(0.0, mf)?;
        x1_raw = x1_raw.add(&dx)?;
        y1_raw = y1_raw.add(&dy)?;
        x2_raw = x2_raw.sub(&dx)?;
        y2_raw = y2_raw.sub(&dy)?;
    }
    let x1 = x1_raw.clamp(0.0, img_w)?;
    let y1 = y1_raw.clamp(0.0, img_h)?;
    let x2 = x2_raw.clamp(0.0, img_w)?;
    let y2 = y2_raw.clamp(0.0, img_h)?;
    let cx = x1.add(&x2)?.mul_scalar(0.5)?;
    let cy = y1.add(&y2)?.mul_scalar(0.5)?;
    let bw = x2.sub(&x1)?.clamp(1e-3, img_w)?;
    let bh = y2.sub(&y1)?.clamp(1e-3, img_h)?;
    Ok(TopkBoxes { x1, y1, x2, y2, cx, cy, bw, bh })
}

/// Build the 9 canonical sampling coordinates `(px, py)` (each `[B, K * 9]` in `F32`) for every box:
/// 4 corners `(x1,y1),(x2,y1),(x1,y2),(x2,y2)`, 4 edge midpoints `(cx,y1),(cx,y2),(x1,cy),(x2,cy)`,
/// and center `(cx,cy)`.
pub(super) fn canonical_9pt_coords(boxes: &TopkBoxes) -> Result<(Tensor, Tensor)> {
    let (b, k) = boxes.x1.dims2()?;
    let px = Tensor::stack(
        &[&boxes.x1, &boxes.x2, &boxes.x1, &boxes.x2, &boxes.cx, &boxes.cx, &boxes.x1, &boxes.x2, &boxes.cx],
        2,
    )?
    .reshape([b, k * 9])?;
    let py = Tensor::stack(
        &[&boxes.y1, &boxes.y1, &boxes.y2, &boxes.y2, &boxes.y1, &boxes.y2, &boxes.cy, &boxes.cy, &boxes.cy],
        2,
    )?
    .reshape([b, k * 9])?;
    Ok((px, py))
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

/// Unfused tensor-composite reference for [`sample_9pt_level`] (also used as fallback when shapes
/// fall outside the fused GPU kernel contract).
pub(super) fn sample_9pt_level_unfused(
    feat: &Tensor,
    px: &Tensor,
    py: &Tensor,
    stride: u32,
    k: usize,
) -> Result<Tensor> {
    let (b, d_s, h_l, w_l) = feat.dims4()?;
    let m = k * 9;
    let feat_f32 = if feat.dtype() == DType::F32 { feat.clone() } else { feat.to_dtype(DType::F32)? };
    let max_x = (w_l.saturating_sub(1)) as f32;
    let max_y = (h_l.saturating_sub(1)) as f32;
    let gx = px.div_scalar(stride as f32)?.sub_scalar(0.5)?.clamp(0.0, max_x)?;
    let gy = py.div_scalar(stride as f32)?.sub_scalar(0.5)?.clamp(0.0, max_y)?;

    let (x0_f, y0_f, idx_4) = folo_core::with_no_grad(|| -> folo_core::Result<(Tensor, Tensor, Tensor)> {
        let x0_f = gx.floor()?;
        let y0_f = gy.floor()?;
        let x1_f = x0_f.add_scalar(1.0)?.clamp(0.0, max_x)?;
        let y1_f = y0_f.add_scalar(1.0)?.clamp(0.0, max_y)?;
        let wf = w_l as f32;
        let y0_row = y0_f.mul_scalar(wf)?;
        let y1_row = y1_f.mul_scalar(wf)?;
        let i00 = y0_row.add(&x0_f)?.to_dtype(DType::U32)?;
        let i01 = y0_row.add(&x1_f)?.to_dtype(DType::U32)?;
        let i10 = y1_row.add(&x0_f)?.to_dtype(DType::U32)?;
        let i11 = y1_row.add(&x1_f)?.to_dtype(DType::U32)?;
        let idx_4 = Tensor::cat(&[&i00, &i01, &i10, &i11], 1)?;
        Ok((x0_f, y0_f, idx_4))
    })?;

    let wx1 = gx.sub(&x0_f)?;
    let wy1 = gy.sub(&y0_f)?;
    let wx0 = wx1.rsub_scalar(1.0)?;
    let wy0 = wy1.rsub_scalar(1.0)?;
    let w00 = wy0.mul(&wx0)?;
    let w01 = wy0.mul(&wx1)?;
    let w10 = wy1.mul(&wx0)?;
    let w11 = wy1.mul(&wx1)?;
    let weights = Tensor::stack(&[&w00, &w01, &w10, &w11], 1)?.unsqueeze(1)?;

    let feat_3d = feat_f32.reshape([b, d_s, h_l * w_l])?;
    let gathered = if folo_core::is_grad_enabled()
        && !feat.device().is_cpu()
        && let Some(g) = folo_gpu::try_gather_last_shared(&feat_3d, &idx_4)?
    {
        g.reshape([b, d_s, 4, m])?
    } else {
        let idx_exp = idx_4.unsqueeze(1)?.broadcast_to([b, d_s, 4 * m])?.contiguous()?;
        feat_3d.gather(2, &idx_exp)?.reshape([b, d_s, 4, m])?
    };
    let sampled = gathered.mul(&weights)?.sum(2, false)?;
    Ok(sampled.reshape([b, d_s, k, 9])?.transpose(1, 2)?.contiguous()?.reshape([b, k, 9 * d_s])?)
}

/// Differentiably sample `feat` (`[B, d_s, H_l, W_l]`, `F32` or `F16`) bilinearly at `(px, py)`
/// (`[B, K * 9]`, `F32`), returning `[B, K, 9 * d_s]` in `F32` with exact `[B, K, d_s, 9]` layout.
///
/// Dispatches to the fused WebGPU-portable WGSL sampler (`folo_gpu::try_bilinear_pts_sample`) on GPU
/// (single forward dispatch for contiguous F32/F16-capable inputs, deterministic backward with zero
/// floating-point atomics) and a direct cache-friendly CPU bilinear loop (with
/// `Tensor::custom_op_only_saved` backward, task-local `try_with_views` over Rayon joins, and
/// deadlock-free serial fallback) on CPU, preserving exact `[B, K, d_s, 9]` channel order and
/// checkpoint weight compatibility with [`sample_9pt_level_unfused`] for all finite and `NaN`
/// gradients (within FMA tolerance `<= 1e-5` F32 / `<= 1e-2` F16; on GPU `DIRECT` maps, `±Inf`
/// upstream gradients on colliding duplicate taps fold `w_hit = Σ w_tap` to avoid spurious `0 * Inf`).
pub(super) fn sample_9pt_level(
    feat: &Tensor,
    px: &Tensor,
    py: &Tensor,
    stride: u32,
    k: usize,
) -> Result<Tensor> {
    let (b, d_s, h_l, w_l) = feat.dims4()?;
    let m_opt = k.checked_mul(9).filter(|&m| px.dims() == [b, m] && py.dims() == [b, m]);
    if !feat.device().is_cpu() {
        if stride > 0
            && m_opt.is_some()
            && let Some(out) = folo_gpu::try_bilinear_pts_sample(feat, px, py, stride as f32, 9)?
        {
            return Ok(out);
        }
        return sample_9pt_level_unfused(feat, px, py, stride, k);
    }

    let feat_dt = feat.dtype();
    let Some(m) = m_opt else {
        return sample_9pt_level_unfused(feat, px, py, stride, k);
    };
    let (Some(hw), Some(q_out)) = (h_l.checked_mul(w_l), d_s.checked_mul(9)) else {
        return sample_9pt_level_unfused(feat, px, py, stride, k);
    };
    let (Some(out_elems), Some(feat_elems), Some(coord_elems)) = (
        b.checked_mul(k).and_then(|bk| bk.checked_mul(q_out)),
        b.checked_mul(d_s).and_then(|bd| bd.checked_mul(hw)),
        b.checked_mul(m),
    ) else {
        return sample_9pt_level_unfused(feat, px, py, stride, k);
    };
    let _ = (feat_elems, coord_elems);
    if stride == 0
        || !matches!(feat_dt, DType::F32 | DType::F16)
        || px.dtype() != DType::F32
        || py.dtype() != DType::F32
        || !px.device().is_cpu()
        || !py.device().is_cpu()
        || (out_elems > 0 && hw == 0)
    {
        return sample_9pt_level_unfused(feat, px, py, stride, k);
    }

    let stride_f = stride as f32;
    let out = if out_elems == 0 {
        let _ng = no_grad();
        Tensor::zeros([b, k, q_out])
    } else {
        let _ng = no_grad();
        const OP: &str = "sample_9pt_level";
        let f_f32 = cpu_f32_contiguous(feat)?;
        let px_d = cpu_f32_contiguous(px)?;
        let py_d = cpu_f32_contiguous(py)?;
        let mut out_vec = folo_core::cpu::take_buffer(out_elems);
        let run_serial = |dst: &mut [f32]| -> folo_core::Result<()> {
            with_views_deadlock_free(&[&f_f32, &px_d, &py_d], |views| -> folo_core::Result<()> {
                let fs = view_f32_slice(&views[0], OP)?;
                let pxs = view_f32_slice(&views[1], OP)?;
                let pys = view_f32_slice(&views[2], OP)?;
                cpu_sample_9pt_fwd_range(fs, pxs, pys, [d_s, h_l, w_l], k, stride_f, 0, dst);
                Ok(())
            })
        };
        let total_q = b * k;
        if cfg!(not(target_arch = "wasm32")) && out_elems >= PAR_ELEMS_THRESHOLD && total_q > 1 {
            let gens = (
                f_f32.storage_write_generation(),
                px_d.storage_write_generation(),
                py_d.storage_write_generation(),
            );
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
                let done = Tensor::try_with_views(&[&f_f32, &px_d, &py_d], |views| {
                    if f_f32.storage_write_generation() != gens.0
                        || px_d.storage_write_generation() != gens.1
                        || py_d.storage_write_generation() != gens.2
                    {
                        return false;
                    }
                    let (fs, pxs, pys) = match (
                        view_f32_slice(&views[0], OP),
                        view_f32_slice(&views[1], OP),
                        view_f32_slice(&views[2], OP),
                    ) {
                        (Ok(f), Ok(px), Ok(py)) => (f, px, py),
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
                return Err(e.into());
            }
            let gens_ok = f_f32.storage_write_generation() == gens.0
                && px_d.storage_write_generation() == gens.1
                && py_d.storage_write_generation() == gens.2;
            if !(ok.load(Ordering::Acquire) && gens_ok) {
                run_serial(&mut out_vec)?;
            }
        } else {
            run_serial(&mut out_vec)?;
        }
        Tensor::from_vec(out_vec, [b, k, q_out])?
    };

    let (need_feat, need_px, need_py) = if is_grad_enabled() {
        (feat.requires_grad(), px.requires_grad(), py.requires_grad())
    } else {
        (false, false, false)
    };
    let need_coords = need_px || need_py;
    if !(need_feat || need_coords) {
        return Ok(out);
    }

    let feat_saved = need_coords.then(|| feat.detach());
    let (px_saved, py_saved) = (px.detach(), py.detach());
    let saved_3 = [feat, px, py];
    let saved_2 = [px, py];
    let saved_slice: &[&Tensor] = if need_coords { &saved_3 } else { &saved_2 };

    Ok(Tensor::custom_op_only_saved("sample_9pt_level_cpu", &[feat, px, py], saved_slice, out, move |g| {
        const OP_BWD: &str = "sample_9pt_level_bwd";
        if !g.device().is_cpu() {
            return Err(CoreError::DeviceMismatch {
                op: OP_BWD,
                lhs: folo_core::Device::Cpu,
                rhs: g.device(),
            });
        }
        if g.dims() != [b, k, q_out] {
            return Err(CoreError::ShapeMismatch {
                op: OP_BWD,
                lhs: folo_core::Shape::new(&[b, k, q_out]),
                rhs: g.shape().clone(),
            });
        }
        if !matches!(g.dtype(), DType::F32 | DType::F16) {
            return Err(CoreError::UnsupportedDType { op: OP_BWD, dtype: g.dtype() });
        }
        let _ng = no_grad();
        if out_elems == 0 {
            let df = need_feat
                .then(|| {
                    let z = Tensor::zeros([b, d_s, h_l, w_l]);
                    if feat_dt == DType::F32 { Ok(z) } else { z.to_dtype(feat_dt) }
                })
                .transpose()?;
            let dpx = need_px.then(|| Tensor::zeros([b, m]));
            let dpy = need_py.then(|| Tensor::zeros([b, m]));
            return Ok(vec![df, dpx, dpy]);
        }

        let g_f32 = cpu_f32_contiguous(g)?;
        let px_c = cpu_f32_contiguous(&px_saved)?;
        let py_c = cpu_f32_contiguous(&py_saved)?;
        let f_f32 = feat_saved.as_ref().map(cpu_f32_contiguous).transpose()?;
        let mut df_vec = if need_feat { vec![0.0f32; feat_elems] } else { Vec::new() };
        let mut dpx_vec = if need_px { vec![0.0f32; coord_elems] } else { Vec::new() };
        let mut dpy_vec = if need_py { vec![0.0f32; coord_elems] } else { Vec::new() };
        let batch_feat = d_s * hw;
        let batch_grad = k * q_out;

        let mut lock_list = Vec::with_capacity(4);
        lock_list.push(&px_c);
        lock_list.push(&py_c);
        lock_list.push(&g_f32);
        if let Some(f_t) = &f_f32 {
            lock_list.push(f_t);
        }
        let run_bwd_serial =
            |df_v: &mut [f32], dpx_v: &mut [f32], dpy_v: &mut [f32]| -> folo_core::Result<()> {
                with_views_deadlock_free(&lock_list, |views| -> folo_core::Result<()> {
                    let pxs = view_f32_slice(&views[0], OP_BWD)?;
                    let pys = view_f32_slice(&views[1], OP_BWD)?;
                    let gs = view_f32_slice(&views[2], OP_BWD)?;
                    let fs = f_f32.as_ref().map(|_| view_f32_slice(&views[3], OP_BWD)).transpose()?;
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

        if cfg!(not(target_arch = "wasm32")) && out_elems >= PAR_ELEMS_THRESHOLD && b > 1 {
            let mut gens = [0u64; 4];
            for (slot, t) in gens.iter_mut().zip(&lock_list) {
                *slot = t.storage_write_generation();
            }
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
                        let done = Tensor::try_with_views(&lock_list, |views| {
                            for (i, t) in lock_list.iter().enumerate() {
                                if t.storage_write_generation() != gens[i] {
                                    return false;
                                }
                            }
                            let (pxs, pys, gs, fs) = match (
                                view_f32_slice(&views[0], OP_BWD),
                                view_f32_slice(&views[1], OP_BWD),
                                view_f32_slice(&views[2], OP_BWD),
                                f_f32.as_ref().map(|_| view_f32_slice(&views[3], OP_BWD)).transpose(),
                            ) {
                                (Ok(px), Ok(py), Ok(g), Ok(f)) => (px, py, g, f),
                                (Err(e), _, _, _)
                                | (_, Err(e), _, _)
                                | (_, _, Err(e), _)
                                | (_, _, _, Err(e)) => {
                                    let mut slot = err.lock().unwrap_or_else(|p| p.into_inner());
                                    if slot.is_none() {
                                        *slot = Some(e);
                                    }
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
            let gens_ok = lock_list.iter().enumerate().all(|(i, t)| t.storage_write_generation() == gens[i]);
            if !(ok.load(Ordering::Acquire) && gens_ok) {
                // Zero accumulated buffers before tear-free serial fallback so partial batches cannot double-count.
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
                let t = Tensor::from_vec(df_vec, [b, d_s, h_l, w_l])?;
                if feat_dt == DType::F32 { Ok(t) } else { t.to_dtype(feat_dt) }
            })
            .transpose()?;
        let d_px = need_px.then(|| Tensor::from_vec(dpx_vec, [b, m])).transpose()?;
        let d_py = need_py.then(|| Tensor::from_vec(dpy_vec, [b, m])).transpose()?;
        Ok(vec![d_feat, d_px, d_py])
    })?)
}

/// Per-query 7-D geometry embedding `[cx/W, cy/H, w/W, h/H, log(w/h), max_cls_logit, iou_logit]`
/// (`[B, K, 7]` in `F32`).
pub(super) fn box_geometry_embedding(
    boxes: &TopkBoxes,
    max_cls_logit: &Tensor,
    iou_logit: &Tensor,
    img_h: f32,
    img_w: f32,
) -> Result<Tensor> {
    let cx_n = boxes.cx.div_scalar(img_w)?;
    let cy_n = boxes.cy.div_scalar(img_h)?;
    let w_n = boxes.bw.div_scalar(img_w)?;
    let h_n = boxes.bh.div_scalar(img_h)?;
    let log_wh = boxes.bw.div(&boxes.bh)?.clamp(1e-4, 1e4)?.log()?;
    Ok(Tensor::stack(&[&cx_n, &cy_n, &w_n, &h_n, &log_wh, max_cls_logit, iou_logit], 2)?)
}

/// Pairwise 5-D geometric relation features `[B, K, K, 5]` in `F32` between query `i` and query `j`:
/// `[log(|cx_i - cx_j|/w_i + eps), log(|cy_i - cy_j|/h_i + eps), log(w_j/w_i), log(h_j/h_i), IoU(b_i, b_j)]`.
///
/// Uses smooth `sqrt(d² + 1e-6)` for `|cx_i - cx_j|` and `|cy_i - cy_j|` so same-row/same-column anchor
/// pairs remain strictly smooth (`C^∞`) for autograd and finite-difference checks.
pub(super) fn pairwise_box_relations(boxes: &TopkBoxes) -> Result<Tensor> {
    let cx_i = boxes.cx.unsqueeze(2)?;
    let cx_j = boxes.cx.unsqueeze(1)?;
    let cy_i = boxes.cy.unsqueeze(2)?;
    let cy_j = boxes.cy.unsqueeze(1)?;
    let bw_i = boxes.bw.unsqueeze(2)?;
    let bw_j = boxes.bw.unsqueeze(1)?;
    let bh_i = boxes.bh.unsqueeze(2)?;
    let bh_j = boxes.bh.unsqueeze(1)?;

    let abs_dx = cx_i.sub(&cx_j)?.square()?.add_scalar(1e-6)?.sqrt()?;
    let abs_dy = cy_i.sub(&cy_j)?.square()?.add_scalar(1e-6)?.sqrt()?;
    let g0 = abs_dx.div(&bw_i)?.add_scalar(1e-3)?.log()?;
    let g1 = abs_dy.div(&bh_i)?.add_scalar(1e-3)?.log()?;
    let g2 = bw_j.div(&bw_i)?.clamp(1e-4, 1e4)?.log()?;
    let g3 = bh_j.div(&bh_i)?.clamp(1e-4, 1e4)?.log()?;

    let ix1 = boxes.x1.unsqueeze(2)?.maximum(&boxes.x1.unsqueeze(1)?)?;
    let iy1 = boxes.y1.unsqueeze(2)?.maximum(&boxes.y1.unsqueeze(1)?)?;
    let ix2 = boxes.x2.unsqueeze(2)?.minimum(&boxes.x2.unsqueeze(1)?)?;
    let iy2 = boxes.y2.unsqueeze(2)?.minimum(&boxes.y2.unsqueeze(1)?)?;
    let inter = ix2.sub(&ix1)?.relu()?.mul(&iy2.sub(&iy1)?.relu()?)?;
    let area = boxes.bw.mul(&boxes.bh)?;
    let union = area.unsqueeze(2)?.add(&area.unsqueeze(1)?)?.sub(&inter)?.maximum_scalar(1e-6)?;
    let iou = inter.div(&union)?;

    Ok(Tensor::stack(&[&g0, &g1, &g2, &g3, &iou], 3)?)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use folo_core::rng::Rng;
    use folo_core::{DType, Tensor, no_grad};

    use super::{PAR_ELEMS_THRESHOLD, sample_9pt_level};

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()
    }

    fn deep_copy(t: &Tensor) -> Tensor {
        Tensor::from_vec(t.to_vec::<f32>().unwrap(), t.shape().clone()).unwrap()
    }

    #[test]
    fn sample_9pt_cpu_fifo_queued_writer_concurrent_and_reverse_scale_many_no_deadlock() {
        let mut rng = Rng::seed(8411);
        // B=2, d_s=32, K=64 -> 2 * 64 * 9 * 32 = 36,864 >= PAR_ELEMS_THRESHOLD (hits parallel fwd & bwd).
        let (b, d_s, h, w, k, stride) = (2usize, 32usize, 4usize, 4usize, 64usize, 8u32);
        assert!(b * k * 9 * d_s >= PAR_ELEMS_THRESHOLD);
        let feat_0 = Tensor::rand_uniform([b, d_s, h, w], -1.0, 1.0, &mut rng);
        let px_0 = Tensor::rand_uniform([b, k * 9], -2.0, 34.0, &mut rng);
        let py_0 = Tensor::rand_uniform([b, k * 9], -2.0, 34.0, &mut rng);
        let up_0 = Tensor::rand_uniform([b, k, 9 * d_s], -0.8, 0.8, &mut rng);

        let feat_after = feat_0.mul_scalar(-2.0).unwrap();
        let up_after = up_0.mul_scalar(-2.0).unwrap();
        let (y_before, y_after) = folo_core::with_no_grad(|| {
            (
                bits(&sample_9pt_level(&feat_0, &px_0, &py_0, stride, k).unwrap()),
                bits(&sample_9pt_level(&feat_after, &px_0, &py_0, stride, k).unwrap()),
            )
        });
        assert_ne!(y_before, y_after);

        let grad_bits = |up: &Tensor| {
            let (f, px, py) = (
                deep_copy(&feat_0).requires_grad_(),
                deep_copy(&px_0).requires_grad_(),
                deep_copy(&py_0).requires_grad_(),
            );
            let gs = sample_9pt_level(&f, &px, &py, stride, k).unwrap().backward_with(up).unwrap();
            (bits(gs.get(&f).unwrap()), bits(gs.get(&px).unwrap()), bits(gs.get(&py).unwrap()))
        };
        let (gb_before, gb_after) = (grad_bits(&up_0), grad_bits(&up_after));
        assert_ne!(gb_before, gb_after);

        // 1. 1-worker breadth-first FIFO Rayon pool with queued writers (forward F32, F16, and backward).
        #[allow(deprecated)]
        let fifo = rayon::ThreadPoolBuilder::new().num_threads(1).breadth_first().build().unwrap();
        let (tx_f, rx_f) = mpsc::channel();
        let (f_fifo, fb_fifo, px_fifo, py_fifo, up_fifo) =
            (deep_copy(&feat_0), deep_copy(&feat_0), deep_copy(&px_0), deep_copy(&py_0), deep_copy(&up_0));
        let f16_fifo = feat_0.to_dtype(DType::F16).unwrap();
        let f16_fifo_src = feat_0.to_dtype(DType::F16).unwrap();
        fifo.spawn(move || {
            let (y_got, _) = rayon::join(
                || {
                    folo_core::with_no_grad(|| {
                        sample_9pt_level(&f_fifo, &px_fifo, &py_fifo, stride, k).unwrap()
                    })
                },
                || {
                    let _g = no_grad();
                    f_fifo.mul_scalar_assign(-2.0).unwrap();
                },
            );
            let (_, _) = rayon::join(
                || {
                    folo_core::with_no_grad(|| {
                        sample_9pt_level(&f16_fifo, &px_fifo, &py_fifo, stride, k).unwrap()
                    })
                },
                || {
                    let _g = no_grad();
                    f16_fifo.copy_from(&f16_fifo_src).unwrap();
                    px_fifo.mul_scalar_assign(1.0).unwrap();
                },
            );
            let (fb, pxb, pyb) = (
                fb_fifo.requires_grad_(),
                deep_copy(&px_fifo).requires_grad_(),
                deep_copy(&py_fifo).requires_grad_(),
            );
            let y_bwd = sample_9pt_level(&fb, &pxb, &pyb, stride, k).unwrap();
            let (g_got, _) = rayon::join(
                || {
                    let gs = y_bwd.backward_with(&up_fifo).unwrap();
                    (bits(gs.get(&fb).unwrap()), bits(gs.get(&pxb).unwrap()), bits(gs.get(&pyb).unwrap()))
                },
                || {
                    let _g = no_grad();
                    up_fifo.mul_scalar_assign(-2.0).unwrap();
                },
            );
            let _ = tx_f.send((bits(&y_got), g_got));
        });
        let (fifo_y, fifo_g) =
            rx_f.recv_timeout(Duration::from_secs(5)).expect("1-worker FIFO Rayon pool deadlocked");
        assert!(fifo_y == y_before || fifo_y == y_after, "FIFO forward produced a torn snapshot");
        assert!(
            fifo_g == gb_before || fifo_g == gb_after,
            "FIFO backward produced a torn/double-counted grad"
        );

        // 2. 2-worker Rayon pool concurrent writer above PAR_ELEMS_THRESHOLD (tear-free fwd & bwd).
        let pool2 = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let (f2, px2, py2, up2) = (deep_copy(&feat_0), deep_copy(&px_0), deep_copy(&py_0), deep_copy(&up_0));
        let (y2, g2) = pool2.install(|| {
            let (y_res, _) = rayon::join(
                || folo_core::with_no_grad(|| sample_9pt_level(&f2, &px2, &py2, stride, k).unwrap()),
                || {
                    let _g = no_grad();
                    f2.mul_scalar_assign(-2.0).unwrap();
                },
            );
            let (fb, pxb, pyb) = (
                deep_copy(&feat_0).requires_grad_(),
                deep_copy(&px2).requires_grad_(),
                deep_copy(&py2).requires_grad_(),
            );
            let yb = sample_9pt_level(&fb, &pxb, &pyb, stride, k).unwrap();
            let (g_res, _) = rayon::join(
                || {
                    let gs = yb.backward_with(&up2).unwrap();
                    (bits(gs.get(&fb).unwrap()), bits(gs.get(&pxb).unwrap()), bits(gs.get(&pyb).unwrap()))
                },
                || {
                    let _g = no_grad();
                    up2.mul_scalar_assign(-2.0).unwrap();
                },
            );
            (bits(&y_res), g_res)
        });
        assert!(y2 == y_before || y2 == y_after, "2-worker forward produced a torn snapshot");
        assert!(g2 == gb_before || g2 == gb_after, "2-worker backward produced a torn/double-counted grad");

        // 3. Reverse-order AB-BA `Tensor::scale_many_` writer against parallel CPU fwd & bwd.
        let (tx_ab, rx_ab) = mpsc::channel();
        let (f_ab, px_ab, py_ab, up_ab) =
            (deep_copy(&feat_0), deep_copy(&px_0), deep_copy(&py_0), deep_copy(&up_0));
        std::thread::spawn(move || {
            let (fw, pxw, pyw, upw) = (f_ab.clone(), px_ab.clone(), py_ab.clone(), up_ab.clone());
            let (s1, s2) = (Tensor::full([1], 1.0), Tensor::full([1], 1.0));
            let writer = std::thread::spawn(move || {
                let _g = no_grad();
                for _ in 0..30 {
                    let _ = Tensor::scale_many_(&[&pyw, &pxw, &fw], &s1, &s2).unwrap();
                    let _ = Tensor::scale_many_(&[&fw, &pyw, &pxw, &upw], &s1, &s2).unwrap();
                }
            });
            let (fl, pxl, pyl) = (f_ab.requires_grad_(), px_ab.requires_grad_(), py_ab.requires_grad_());
            for _ in 0..20 {
                let y = sample_9pt_level(&fl, &pxl, &pyl, stride, k).unwrap();
                let gs = y.backward_with(&up_ab).unwrap();
                assert!(gs.get(&fl).is_some() && gs.get(&pxl).is_some() && gs.get(&pyl).is_some());
            }
            writer.join().unwrap();
            let _ = tx_ab.send(());
        });
        rx_ab.recv_timeout(Duration::from_secs(5)).expect("CPU AB-BA deadlock against reverse scale_many_");
    }
}
