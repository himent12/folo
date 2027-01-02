//! Differentiable top-K DFL box decoding, 9-point multi-scale bilinear feature sampling,
//! query geometry embeddings, and pairwise geometric relation features for [`super::SparseQueryRefiner`].

mod cpu;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

use folo_core::{DType, Error as CoreError, Tensor, is_grad_enabled};
use folo_nn::Result;

use self::cpu::{cpu_sample_9pt_bwd, cpu_sample_9pt_fwd};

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

impl TopkBoxes {
    /// Pack `(x1, y1, x2, y2)` into a single `[B, K, 4]` `F32` tensor for fused GPU geometric bias.
    pub(super) fn as_xyxy(&self) -> Result<Tensor> {
        Ok(Tensor::stack(&[&self.x1, &self.y1, &self.x2, &self.y2], 2)?)
    }

    /// Clamp raw `(x1, y1, x2, y2)` into `[0, img_w]×[0, img_h]`, reshape to `shape`, and derive `(cx, cy, bw, bh)`.
    pub(super) fn from_clamped_xyxy(
        (x1, y1, x2, y2): (Tensor, Tensor, Tensor, Tensor),
        shape: Option<[usize; 2]>,
        img_h: f32,
        img_w: f32,
    ) -> Result<Self> {
        let clamp_opt = |t: Tensor, hi: f32| -> folo_core::Result<Tensor> {
            let c = t.clamp(0.0, hi)?;
            match shape {
                Some(s) => c.reshape(s),
                None => Ok(c),
            }
        };
        let (x1, y1, x2, y2) =
            (clamp_opt(x1, img_w)?, clamp_opt(y1, img_h)?, clamp_opt(x2, img_w)?, clamp_opt(y2, img_h)?);
        let (cx, cy) = (x1.add(&x2)?.mul_scalar(0.5)?, y1.add(&y2)?.mul_scalar(0.5)?);
        let (bw, bh) = (x2.sub(&x1)?.clamp(1e-3, img_w)?, y2.sub(&y1)?.clamp(1e-3, img_h)?);
        Ok(Self { x1, y1, x2, y2, cx, cy, bw, bh })
    }

    /// Reshape all 8 `[B, K]` box fields to `shape`.
    pub(super) fn reshape(&self, shape: [usize; 2]) -> Result<Self> {
        Ok(Self {
            x1: self.x1.reshape(shape)?,
            y1: self.y1.reshape(shape)?,
            x2: self.x2.reshape(shape)?,
            y2: self.y2.reshape(shape)?,
            cx: self.cx.reshape(shape)?,
            cy: self.cy.reshape(shape)?,
            bw: self.bw.reshape(shape)?,
            bh: self.bh.reshape(shape)?,
        })
    }
}

/// Differentiable equivalent of [`crate::boxes::Xyxy::remove_dfl_margin`] for `(x1, y1, x2, y2)`.
pub(super) fn remove_dfl_margin_xyxy(
    (mut x1, mut y1, mut x2, mut y2): (Tensor, Tensor, Tensor, Tensor),
    dfl_margin: u32,
) -> folo_core::Result<(Tensor, Tensor, Tensor, Tensor)> {
    if dfl_margin > 0 {
        let mf = dfl_margin as f32;
        let dx = x2.sub(&x1)?.relu()?.sub_scalar(0.5)?.mul_scalar(0.5)?.clamp(0.0, mf)?;
        let dy = y2.sub(&y1)?.relu()?.sub_scalar(0.5)?.mul_scalar(0.5)?.clamp(0.0, mf)?;
        (x1, y1, x2, y2) = (x1.add(&dx)?, y1.add(&dy)?, x2.sub(&dx)?, y2.sub(&dy)?);
    }
    Ok((x1, y1, x2, y2))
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
    let a_sel = anchors_tbl.index_select(1, &idx_u32.reshape([b * k])?)?.reshape([3, b, k])?;
    let a_row = |i| a_sel.narrow(0, i, 1)?.reshape([b, k]);
    let (ax, ay, st) = (a_row(0)?, a_row(1)?, a_row(2)?);
    let d_side = |i| dist.narrow(1, i, 1)?.reshape([b, k])?.mul(&st);
    let raw = (ax.sub(&d_side(0)?)?, ay.sub(&d_side(1)?)?, ax.add(&d_side(2)?)?, ay.add(&d_side(3)?)?);
    TopkBoxes::from_clamped_xyxy(remove_dfl_margin_xyxy(raw, dfl_margin)?, None, img_h, img_w)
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

    let (x0_f, y0_f, idx_4) = folo_core::with_no_grad(|| -> folo_core::Result<_> {
        let (x0_f, y0_f) = (gx.floor()?, gy.floor()?);
        let x1_f = x0_f.add_scalar(1.0)?.clamp(0.0, max_x)?;
        let y1_f = y0_f.add_scalar(1.0)?.clamp(0.0, max_y)?;
        let (y0_row, y1_row) = (y0_f.mul_scalar(w_l as f32)?, y1_f.mul_scalar(w_l as f32)?);
        let idx_4 = Tensor::cat(
            &[
                &y0_row.add(&x0_f)?.to_dtype(DType::U32)?,
                &y0_row.add(&x1_f)?.to_dtype(DType::U32)?,
                &y1_row.add(&x0_f)?.to_dtype(DType::U32)?,
                &y1_row.add(&x1_f)?.to_dtype(DType::U32)?,
            ],
            1,
        )?;
        Ok((x0_f, y0_f, idx_4))
    })?;

    let (wx1, wy1) = (gx.sub(&x0_f)?, gy.sub(&y0_f)?);
    let (wx0, wy0) = (wx1.rsub_scalar(1.0)?, wy1.rsub_scalar(1.0)?);
    let w4 = [&wy0.mul(&wx0)?, &wy0.mul(&wx1)?, &wy1.mul(&wx0)?, &wy1.mul(&wx1)?];
    let weights = Tensor::stack(&w4, 1)?.unsqueeze(1)?;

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
/// `Tensor::custom_op_only_saved` backward, serial F16/strided gather under deduplicated reads,
/// task-local `try_with_views` over Rayon joins, saved-input generation checks, and bounded contention
/// retries) on CPU, preserving exact `[B, K, d_s, 9]` channel order and checkpoint weight compatibility
/// with [`sample_9pt_level_unfused`] for all finite and `NaN` gradients (within FMA tolerance
/// `<= 1e-5` F32 / `<= 1e-2` F16; on GPU `DIRECT` maps, `±Inf` upstream gradients on colliding
/// duplicate taps fold `w_hit = Σ w_tap` to avoid spurious `0 * Inf`).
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
    let Some((_m, hw, q_out, out_elems, feat_elems, coord_elems)) = (|| {
        let m = m_opt?;
        let (hw, q_out) = (h_l.checked_mul(w_l)?, d_s.checked_mul(9)?);
        Some((
            m,
            hw,
            q_out,
            b.checked_mul(k)?.checked_mul(q_out)?,
            b.checked_mul(d_s)?.checked_mul(hw)?,
            b.checked_mul(m)?,
        ))
    })() else {
        return sample_9pt_level_unfused(feat, px, py, stride, k);
    };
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
    // Raw slice kernels and `Tensor::{zeros,from_vec}` never record on autograd; avoid holding
    // thread-local `no_grad()` across Rayon joins so unrelated queued sibling tasks keep their graph.
    let (out, [feat_gen, px_gen, py_gen]) = if out_elems == 0 {
        let gens =
            [feat.storage_write_generation(), px.storage_write_generation(), py.storage_write_generation()];
        (Tensor::zeros([b, k, q_out]), gens)
    } else {
        let (out_vec, gens) = cpu_sample_9pt_fwd(
            feat,
            px,
            py,
            [b, d_s, h_l, w_l],
            k,
            stride_f,
            [feat_elems, coord_elems, out_elems],
        )?;
        (Tensor::from_vec(out_vec, [b, k, q_out])?, gens)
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
    const OP_NODE: &str = "sample_9pt_level_cpu";

    Ok(Tensor::custom_op_only_saved(OP_NODE, &[feat, px, py], saved_slice, out, move |g| {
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
        cpu_sample_9pt_bwd(
            OP_NODE,
            OP_BWD,
            g,
            &px_saved,
            &py_saved,
            feat_saved.as_ref(),
            [feat_gen, px_gen, py_gen],
            [b, d_s, h_l, w_l],
            k,
            stride_f,
            [feat_elems, coord_elems, out_elems],
            feat_dt,
            [need_feat, need_px, need_py],
        )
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
    let (cx_n, cy_n, w_n, h_n) = (
        boxes.cx.div_scalar(img_w)?,
        boxes.cy.div_scalar(img_h)?,
        boxes.bw.div_scalar(img_w)?,
        boxes.bh.div_scalar(img_h)?,
    );
    let log_wh = boxes.bw.div(&boxes.bh)?.clamp(1e-4, 1e4)?.log()?;
    Ok(Tensor::stack(&[&cx_n, &cy_n, &w_n, &h_n, &log_wh, max_cls_logit, iou_logit], 2)?)
}

/// Pairwise 5-D geometric relation features `[B, K, K, 5]` in `F32` between query `i` and query `j`:
/// `[log(|cx_i - cx_j|/w_i + eps), log(|cy_i - cy_j|/h_i + eps), log(w_j/w_i), log(h_j/h_i), IoU(b_i, b_j)]`.
///
/// Uses smooth `sqrt(d² + 1e-6)` for `|cx_i - cx_j|` and `|cy_i - cy_j|` so same-row/same-column anchor
/// pairs remain strictly smooth (`C^∞`) for autograd and finite-difference checks.
pub(super) fn pairwise_box_relations(boxes: &TopkBoxes) -> Result<Tensor> {
    let pair = |t: &Tensor| Ok::<_, folo_core::Error>((t.unsqueeze(2)?, t.unsqueeze(1)?));
    let ((cx_i, cx_j), (cy_i, cy_j), (bw_i, bw_j), (bh_i, bh_j)) =
        (pair(&boxes.cx)?, pair(&boxes.cy)?, pair(&boxes.bw)?, pair(&boxes.bh)?);

    let g0 = cx_i.sub(&cx_j)?.square()?.add_scalar(1e-6)?.sqrt()?.div(&bw_i)?.add_scalar(1e-3)?.log()?;
    let g1 = cy_i.sub(&cy_j)?.square()?.add_scalar(1e-6)?.sqrt()?.div(&bh_i)?.add_scalar(1e-3)?.log()?;
    let g2 = bw_j.div(&bw_i)?.clamp(1e-4, 1e4)?.log()?;
    let g3 = bh_j.div(&bh_i)?.clamp(1e-4, 1e4)?.log()?;

    let ix1 = boxes.x1.unsqueeze(2)?.maximum(&boxes.x1.unsqueeze(1)?)?;
    let iy1 = boxes.y1.unsqueeze(2)?.maximum(&boxes.y1.unsqueeze(1)?)?;
    let ix2 = boxes.x2.unsqueeze(2)?.minimum(&boxes.x2.unsqueeze(1)?)?;
    let iy2 = boxes.y2.unsqueeze(2)?.minimum(&boxes.y2.unsqueeze(1)?)?;
    let inter = ix2.sub(&ix1)?.relu()?.mul(&iy2.sub(&iy1)?.relu()?)?;
    let (a_i, a_j) = pair(&boxes.bw.mul(&boxes.bh)?)?;
    let iou = inter.div(&a_i.add(&a_j)?.sub(&inter)?.maximum_scalar(1e-6)?)?;
    Ok(Tensor::stack(&[&g0, &g1, &g2, &g3, &iou], 3)?)
}

/// Pairwise 5-D geometric relation features `[B, N, N, 5]` in `F32` directly from a packed `[B, N, 4]`
/// `[x1, y1, x2, y2]` box tensor (CPU / fallback counterpart to `folo_gpu::try_sparse_geo_bias`).
pub(super) fn pairwise_box_relations_xyxy(boxes_xyxy: &Tensor) -> Result<Tensor> {
    let (b, n, c4) = boxes_xyxy.dims3()?;
    if c4 != 4 {
        return Err(folo_nn::Error::Invalid(format!(
            "pairwise_box_relations_xyxy: expected [B, N, 4], got {:?}",
            boxes_xyxy.dims()
        )));
    }
    let col = |i| boxes_xyxy.narrow(2, i, 1)?.reshape([b, n]);
    let (x1, y1, x2, y2) = (col(0)?, col(1)?, col(2)?, col(3)?);
    let (cx, cy) = (x1.add(&x2)?.mul_scalar(0.5)?, y1.add(&y2)?.mul_scalar(0.5)?);
    let (bw, bh) = (x2.sub(&x1)?.maximum_scalar(1e-3)?, y2.sub(&y1)?.maximum_scalar(1e-3)?);
    pairwise_box_relations(&TopkBoxes { x1, y1, x2, y2, cx, cy, bw, bh })
}
