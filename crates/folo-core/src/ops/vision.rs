//! Detector pre- and post-processing behind optional `Backend` hooks (`Ok(None)` when unsupported).

use smallvec::SmallVec;

use super::{cast_dtype, grads, opt_unsupported, to_f32_detached, with_views_dyn, with_views_of};
use crate::backend::{ClassSites, DETECT_RECORD_WORDS, DetectDecode, LetterboxImage, SiteLevel};
use crate::{CpuStorage, DType, Device, Error, Result, Shape, Storage, Tensor};

fn wrap_opt(r: Result<Storage>, shape: impl FnOnce() -> Shape, op: &'static str) -> Result<Option<Tensor>> {
    opt_unsupported(r)?.map(|s| Tensor::wrap(s, shape(), op)).transpose()
}

fn check_ps_grad(g: &Tensor, dev: Device, dims: [usize; 4], op: &'static str) -> Result<()> {
    if g.device() != dev {
        return Err(Error::DeviceMismatch { op, lhs: dev, rhs: g.device() });
    }
    if !g.dtype().is_float() {
        return Err(Error::UnsupportedDType { op, dtype: g.dtype() });
    }
    if g.dims() != dims {
        return Err(Error::ShapeMismatch { op, lhs: Shape::new(&dims), rhs: g.shape().clone() });
    }
    Ok(())
}

fn run_ps_chunks(buf: &mut [f32], chunk: usize, parallel: bool, f: &(impl Fn(usize, &mut [f32]) + Sync)) {
    if parallel {
        crate::cpu::par_chunks(buf, chunk, f);
    } else {
        for (i, c) in buf.chunks_exact_mut(chunk).enumerate() {
            f(i, c);
        }
    }
}

impl Tensor {
    /// Convert `U8` tensor to `out_dtype` (`F32`/`F16`) multiplied by `scale` (not recorded by autograd).
    pub fn u8_to_float_scale(&self, scale: f32, out_dtype: DType) -> Result<Tensor> {
        const OP: &str = "u8_to_float_scale";
        self.check_dtype(DType::U8, OP)?;
        if !matches!(out_dtype, DType::F32 | DType::F16) {
            return Err(Error::UnsupportedDType { op: OP, dtype: out_dtype });
        }
        if self.is_contiguous() {
            let b = self.backend()?;
            match self.with_view(|v| b.u8_to_float_scale(v, scale, out_dtype)) {
                Ok(s) => return Tensor::wrap(s, self.shape().clone(), OP),
                Err(Error::NotSupported { .. }) => {}
                Err(Error::UnsupportedDType { .. }) if out_dtype == DType::F16 => {}
                Err(e) => return Err(e),
            }
        }
        crate::with_no_grad(|| self.to_dtype(DType::F32)?.mul_scalar(scale)?.to_dtype(out_dtype))
    }

    /// Letterbox `U8` RGB images (`[H_i, W_i, 3]`) onto a `[B, 3, OH, OW]` canvas; `Ok(None)` if unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn letterbox_rgb8(
        images: &[&Tensor],
        taps: &Tensor,
        geoms: &[LetterboxImage],
        out_hw: [usize; 2],
        pad_value: u8,
        scale: f32,
        dtype: DType,
    ) -> Result<Option<Tensor>> {
        const OP: &str = "letterbox_rgb8";
        let first = *images.first().ok_or_else(|| Error::invalid_arg(OP, "no images given"))?;
        if images.len() != geoms.len() {
            return Err(Error::invalid_arg(
                OP,
                format!("{} images but {} geometries", images.len(), geoms.len()),
            ));
        }
        if taps.dtype() != DType::U32 || taps.rank() != 1 {
            return Err(Error::invalid_shape(OP, taps.shape(), "taps must be a U32 vector"));
        }
        let [oh, ow] = out_hw;
        for (im, g) in images.iter().zip(geoms) {
            first.check_same_device(im, OP)?;
            im.check_dtype(DType::U8, OP)?;
            if im.dims() != [g.src[1], g.src[0], 3] {
                return Err(Error::invalid_shape(
                    OP,
                    im.shape(),
                    format!("expected [{}, {}, 3]", g.src[1], g.src[0]),
                ));
            }
            let fits = g.src.iter().chain(&g.resized).chain(&g.prefilter).all(|&v| v > 0)
                && g.pad[0] + g.resized[0] <= ow
                && g.pad[1] + g.resized[1] <= oh
                && g.taps + 3 * (g.resized[0] + g.resized[1]) <= taps.numel();
            if !fits {
                return Err(Error::invalid_arg(
                    OP,
                    format!("geometry {g:?} does not fit a {oh}x{ow} canvas"),
                ));
            }
        }
        first.check_same_device(taps, OP)?;
        let b = first.backend()?;
        if !(dtype == DType::F32 || dtype == DType::F16 && b.computes_f16()) {
            return Err(Error::UnsupportedDType { op: OP, dtype });
        }
        let k = images.len();
        let mut ts: SmallVec<[&Tensor; 16]> = SmallVec::with_capacity(k + 1);
        ts.extend_from_slice(images);
        ts.push(taps);
        let r =
            with_views_dyn(&ts, |v| b.letterbox_rgb8(&v[..k], v[k], geoms, out_hw, pad_value, scale, dtype));
        wrap_opt(r, || Shape::new(&[k, 3, oh, ow]), OP)
    }

    /// Decode raw head outputs into `U32 [B, 1 + 7*A]` candidate records; `Ok(None)` if unsupported.
    pub fn detect_candidates(
        box_raw: &Tensor,
        cls_raw: &Tensor,
        anchors: &Tensor,
        p: &DetectDecode,
    ) -> Result<Option<Tensor>> {
        Self::detect_candidates_with_iou(box_raw, cls_raw, None, anchors, p, 0.0)
    }

    /// Decode raw head outputs into `U32 [B, 1 + 7*A]` candidate records with optional fused IoU quality
    /// logits (`iou_raw: Option<[B, 1, A]>` with exponent `iou_alpha` in `0..=1`); `Ok(None)` if unsupported.
    ///
    /// When `iou_raw` is `Some` and `iou_alpha > 0.0`, fuses `clamp(p_cls, 0, 1)^(1 - iou_alpha) *
    /// sigmoid(iou_logit)^iou_alpha` in `F32` inside the decode kernel, thresholding directly against
    /// `p.conf` while preserving exact first-class tie-breaking.
    pub fn detect_candidates_with_iou(
        box_raw: &Tensor,
        cls_raw: &Tensor,
        iou_raw: Option<&Tensor>,
        anchors: &Tensor,
        p: &DetectDecode,
        iou_alpha: f32,
    ) -> Result<Option<Tensor>> {
        const OP: &str = "detect_candidates";
        box_raw.check_float(OP)?;
        cls_raw.check_float_like(box_raw, OP)?;
        anchors.check_f32(OP)?;
        box_raw.check_same_device_all(&[cls_raw, anchors], OP)?;
        if !iou_alpha.is_finite() || !(0.0..=1.0).contains(&iou_alpha) {
            return Err(Error::invalid_arg(OP, format!("iou_alpha must be in 0..=1, got {iou_alpha}")));
        }
        let bad = |t: &Tensor| Error::invalid_shape(OP, t.shape(), format!("does not match {p:?}"));
        let [b, r, a] = *box_raw.dims() else { return Err(bad(box_raw)) };
        if p.reg_max == 0 || p.reg_max.checked_mul(4) != Some(r) || a == 0 {
            return Err(bad(box_raw));
        }
        if cls_raw.dims() != [b, p.num_classes, a] || p.num_classes == 0 {
            return Err(bad(cls_raw));
        }
        if anchors.dims() != [3, a] {
            return Err(bad(anchors));
        }
        if let Some(iou) = iou_raw {
            iou.check_float_like(box_raw, OP)?;
            box_raw.check_same_device(iou, OP)?;
            if iou.dims() != [b, 1, a] {
                return Err(bad(iou));
            }
        }
        let be = box_raw.backend()?;
        let eff_alpha = if iou_raw.is_some() { iou_alpha } else { 0.0 };
        let r = if let Some(iou) = iou_raw {
            with_views_dyn(&[box_raw, cls_raw, anchors, iou], |v| {
                be.detect_candidates_with_iou(v[0], v[1], Some(v[3]), v[2], p, eff_alpha)
            })
        } else {
            with_views_dyn(&[box_raw, cls_raw, anchors], |v| {
                be.detect_candidates_with_iou(v[0], v[1], None, v[2], p, 0.0)
            })
        };
        wrap_opt(r, || Shape::new(&[b, 1 + DETECT_RECORD_WORDS * a]), OP)
    }

    /// Candidate-first class pass returning `(sites, recs, field)` `U32` tensors; `Ok(None)` if unsupported.
    pub fn detect_class_sites(&self, p: &ClassSites) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        const OP: &str = "detect_class_sites";
        self.check_float(OP)?;
        let (b, nc, h, w) = self.check_nchw(OP)?;
        if nc == 0 || h * w == 0 || p.cap == 0 {
            return Err(Error::invalid_shape(OP, self.shape(), format!("empty level or no slots ({p:?})")));
        }
        let be = self.backend()?;
        let Some((s, r, f)) = opt_unsupported(with_views_dyn(&[self], |v| be.detect_class_sites(v[0], p)))?
        else {
            return Ok(None);
        };
        Ok(Some((
            Tensor::wrap(s, Shape::new(&[b, 1 + p.cap]), OP)?,
            Tensor::wrap(r, Shape::new(&[b, 2 * p.cap]), OP)?,
            Tensor::wrap(f, Shape::new(&[b, 1 + (9 * p.cap).min(h * w)]), OP)?,
        )))
    }

    /// Decode per-level box logits at candidate slots into `U32 [B, 2 + 7*sum(cap)]`; `Ok(None)` if unsupported.
    pub fn detect_decode_sites(
        levels: &[(&Tensor, &Tensor, &Tensor, usize, f32, usize)],
        reg_max: usize,
    ) -> Result<Option<Tensor>> {
        const OP: &str = "detect_decode_sites";
        let Some(&(first, ..)) = levels.first() else {
            return Err(Error::invalid_arg(OP, "no levels given"));
        };
        first.check_float(OP)?;
        let (b, mut slots, mut ts) =
            (first.dims().first().copied().unwrap_or(0), 0, Vec::with_capacity(3 * levels.len()));
        for &(raw, sites, recs, ..) in levels {
            raw.check_float_like(first, OP)?;
            let cap = sites.dims().get(1).map_or(0, |w| w.saturating_sub(1));
            if raw.dims() != [b, 4 * reg_max, cap] || cap == 0 || reg_max == 0 {
                return Err(Error::invalid_shape(OP, raw.shape(), "box logits must be [B, 4·reg_max, cap]"));
            }
            if sites.dtype() != DType::U32 || recs.dtype() != DType::U32 || recs.dims() != [b, 2 * cap] {
                return Err(Error::invalid_shape(OP, recs.shape(), "sites and records must be U32 lists"));
            }
            first.check_same_device_all(&[raw, sites, recs], OP)?;
            ts.extend([raw, sites, recs]);
            slots += cap;
        }
        let be = first.backend()?;
        let r = with_views_dyn(&ts, |v| {
            let lv: Vec<SiteLevel<'_>> = levels
                .iter()
                .enumerate()
                .map(|(l, &(_, _, _, width, stride, start))| SiteLevel {
                    raw: v[3 * l],
                    sites: v[3 * l + 1],
                    recs: v[3 * l + 2],
                    width,
                    stride,
                    start,
                })
                .collect();
            be.detect_decode_sites(&lv, reg_max)
        });
        wrap_opt(r, || Shape::new(&[b, 2 + DETECT_RECORD_WORDS * slots]), OP)
    }

    /// Content-adaptive `3×3` peak-preserving lateral suppression:
    /// `out = self - softplus(alpha_raw) * sigmoid(gate_logit) * (max_pool2d(self, 3, 1, 1) - self)`.
    ///
    /// - `self` (`cls`): `[B, C, H, W]` (`F32` or `F16`).
    /// - `alpha_raw`: `[C]` (`F32` or `F16`).
    /// - `gate_logit`: `[B, 1, H, W]` (`F32` or `F16`).
    ///
    /// Computation runs in `F32`; output keeps `self.dtype()`, and parameter/gate reductions accumulate in
    /// `F32` before matching their input dtypes.
    pub fn peak_suppress(&self, alpha_raw: &Tensor, gate_logit: &Tensor) -> Result<Tensor> {
        const OP: &str = "peak_suppress";
        self.check_same_device_all(&[alpha_raw, gate_logit], OP)?;
        for t in [self, alpha_raw, gate_logit] {
            if !t.dtype().is_float() {
                return Err(Error::UnsupportedDType { op: OP, dtype: t.dtype() });
            }
        }
        let (b, c, h, w) = self.check_nchw(OP)?;
        if alpha_raw.dims() != [c] {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: Shape::new(&[c]),
                rhs: alpha_raw.shape().clone(),
            });
        }
        if gate_logit.dims() != [b, 1, h, w] {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: Shape::new(&[b, 1, h, w]),
                rhs: gate_logit.shape().clone(),
            });
        }

        let dev = self.device();
        let (cls_dt, alpha_dt, gate_dt) = (self.dtype(), alpha_raw.dtype(), gate_logit.dtype());
        if b == 0 || c == 0 || h == 0 || w == 0 {
            let out = Tensor::zeros_with([b, c, h, w], cls_dt, dev)?;
            if !Tensor::needs_track(&[self, alpha_raw, gate_logit]) {
                return Ok(out);
            }
            let (req_c, req_a, req_g) =
                (self.requires_grad(), alpha_raw.requires_grad(), gate_logit.requires_grad());
            return Ok(out.track_only_saved(OP, &[self, alpha_raw, gate_logit], SmallVec::new(), move |g| {
                check_ps_grad(g, dev, [b, c, h, w], OP)?;
                Ok(grads![
                    req_c.then(|| Tensor::zeros_with([b, c, h, w], cls_dt, dev)).transpose()?,
                    req_a.then(|| Tensor::zeros_with([c], alpha_dt, dev)).transpose()?,
                    req_g.then(|| Tensor::zeros_with([b, 1, h, w], gate_dt, dev)).transpose()?,
                ])
            }));
        }

        let be = self.backend()?;
        let has_f16 = cls_dt == DType::F16 || alpha_dt == DType::F16 || gate_dt == DType::F16;
        if has_f16 && !be.computes_f16() {
            let (c32, a32, g32) = (
                cast_dtype(self.clone(), DType::F32)?,
                cast_dtype(alpha_raw.clone(), DType::F32)?,
                cast_dtype(gate_logit.clone(), DType::F32)?,
            );
            return cast_dtype(c32.peak_suppress(&a32, &g32)?, cls_dt);
        }

        let fused = opt_unsupported(with_views_of([self, alpha_raw, gate_logit], |[cv, av, gv]| {
            be.peak_suppress(cv, av, gv)
        }))?;
        let Some(ys) = fused else {
            if dev.is_cpu() {
                return peak_suppress_cpu_f32(self, alpha_raw, gate_logit);
            }
            return peak_suppress_composite(self, alpha_raw, gate_logit);
        };

        let out = Tensor::wrap(ys, self.shape().clone(), OP)?;
        if !Tensor::needs_track(&[self, alpha_raw, gate_logit]) {
            return Ok(out);
        }
        let (cls_inp, cls_d) = (self.clone(), self.detach());
        let (alpha_inp, alpha_d) = (alpha_raw.clone(), alpha_raw.detach());
        let (gate_inp, gate_d) = (gate_logit.clone(), gate_logit.detach());
        Ok(out.track_saved_cells(OP, &[self, alpha_raw, gate_logit], SmallVec::new(), move |g| {
            check_ps_grad(g, cls_d.device(), [b, c, h, w], OP)?;
            let need = [cls_inp.requires_grad(), alpha_inp.requires_grad(), gate_inp.requires_grad()];
            if !need.iter().any(|&v| v) {
                return Ok(grads![None, None, None]);
            }
            let be = cls_d.backend()?;
            let g_use = if g.dtype() == DType::F16 && !be.computes_f16() {
                g.to_dtype(DType::F32)?
            } else {
                g.clone()
            };
            let res =
                opt_unsupported(with_views_of([&cls_d, &alpha_d, &gate_d, &g_use], |[cv, av, gv, dyv]| {
                    be.peak_suppress_backward(cv, av, gv, dyv, need)
                }))?;
            let Some([dcs, das, dgs]) = res else {
                return peak_suppress_backward_composite(&cls_d, &alpha_d, &gate_d, &g_use, need);
            };
            Ok(grads![
                dcs.map(|s| Tensor::wrap(s, cls_d.shape().clone(), OP)).transpose()?,
                das.map(|s| cast_dtype(Tensor::wrap(s, Shape::new(&[c]), OP)?, alpha_dt)).transpose()?,
                dgs.map(|s| Tensor::wrap(s, gate_d.shape().clone(), OP)).transpose()?,
            ])
        }))
    }
}

#[inline]
fn ps_softplus_f32(x: f32) -> f32 {
    if x.is_nan() || x > 88.0 {
        x
    } else if x <= -88.722_84 {
        0.0
    } else {
        x.max(0.0) + (-x.abs()).exp().ln_1p()
    }
}

#[inline]
fn ps_sigmoid_f32(x: f32) -> f32 {
    if x.is_nan() {
        x
    } else if x <= -88.722_84 {
        0.0
    } else if x >= 88.0 {
        1.0
    } else if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn ps_window_argmax(plane: &[f32], h: usize, w: usize, y: usize, x: usize) -> (f32, usize) {
    let y0 = y.saturating_sub(1);
    let y1 = (y + 1).min(h - 1);
    let x0 = x.saturating_sub(1);
    let x1 = (x + 1).min(w - 1);
    let mut best = f32::NEG_INFINITY;
    let mut win = 0usize;
    let mut first = true;
    for ny in y0..=y1 {
        let row = ny * w;
        for nx in x0..=x1 {
            let at = row + nx;
            let v = plane[at];
            if first || v > best || (v.is_nan() && !best.is_nan()) {
                best = v;
                win = at;
                first = false;
            }
        }
    }
    (best, win)
}

fn peak_suppress_cpu_f32(cls: &Tensor, alpha_raw: &Tensor, gate_logit: &Tensor) -> Result<Tensor> {
    const OP: &str = "peak_suppress";
    let (b, c, h, w) = cls.dims4()?;
    let hw = h * w;
    let total = b * c * hw;
    let out_vec = with_views_of([cls, alpha_raw, gate_logit], |[cv, av, gv]| -> Result<Vec<f32>> {
        let cs = crate::cpu::contiguous_f32(&cv, OP)?;
        let als = crate::cpu::contiguous_f32(&av, OP)?;
        let gs = crate::cpu::contiguous_f32(&gv, OP)?;
        let alphas: Vec<f32> = als.iter().map(|&v| ps_softplus_f32(v)).collect();
        let gates: Vec<f32> = gs.iter().map(|&v| ps_sigmoid_f32(v)).collect();
        let mut dst = crate::cpu::alloc_uninit(total);
        let run_plane = |pl: usize, out_p: &mut [f32]| {
            let bi = pl / c;
            let ci = pl % c;
            let a = alphas[ci];
            let g_b = &gates[bi * hw..(bi + 1) * hw];
            let z_p = &cs[pl * hw..(pl + 1) * hw];
            for y in 0..h {
                let row = y * w;
                for x in 0..w {
                    let idx = row + x;
                    let (m, _) = ps_window_argmax(z_p, h, w, y, x);
                    let z = z_p[idx];
                    out_p[idx] = z - ((m - z) * g_b[idx]) * a;
                }
            }
        };
        run_ps_chunks(&mut dst, hw, total >= crate::cpu::PAR_MIN && b * c > 1, &run_plane);
        Ok(dst)
    })?;
    let out = Tensor::from_storage(Storage::Cpu(CpuStorage::F32(out_vec)), cls.shape().clone())?;
    if !Tensor::needs_track(&[cls, alpha_raw, gate_logit]) {
        return Ok(out);
    }
    let (cls_inp, cls_d) = (cls.clone(), cls.detach());
    let (alpha_inp, alpha_d) = (alpha_raw.clone(), alpha_raw.detach());
    let (gate_inp, gate_d) = (gate_logit.clone(), gate_logit.detach());
    Ok(out.track_saved_cells(OP, &[cls, alpha_raw, gate_logit], SmallVec::new(), move |g| {
        check_ps_grad(g, cls_d.device(), [b, c, h, w], OP)?;
        let need = [cls_inp.requires_grad(), alpha_inp.requires_grad(), gate_inp.requires_grad()];
        if !need.iter().any(|&v| v) {
            return Ok(grads![None, None, None]);
        }
        peak_suppress_backward_cpu_f32(&cls_d, &alpha_d, &gate_d, &to_f32_detached(g)?, need)
    }))
}

fn peak_suppress_backward_cpu_f32(
    cls: &Tensor,
    alpha_raw: &Tensor,
    gate_logit: &Tensor,
    grad: &Tensor,
    need: [bool; 3],
) -> Result<SmallVec<[Option<Tensor>; 2]>> {
    const OP: &str = "peak_suppress_backward";
    let (b, c, h, w) = cls.dims4()?;
    let hw = h * w;
    let total = b * c * hw;
    type PeakSuppressGradVecs = (Option<Vec<f32>>, Option<Vec<f32>>, Option<Vec<f32>>);
    let (dc_v, da_v, dg_v) = with_views_of(
        [cls, alpha_raw, gate_logit, grad],
        |[cv, av, gv, dyv]| -> Result<PeakSuppressGradVecs> {
            let cs = crate::cpu::contiguous_f32(&cv, OP)?;
            let als = crate::cpu::contiguous_f32(&av, OP)?;
            let gs = crate::cpu::contiguous_f32(&gv, OP)?;
            let dys = crate::cpu::contiguous_f32(&dyv, OP)?;
            let alphas: Vec<f32> = als.iter().map(|&v| ps_softplus_f32(v)).collect();
            let gates: Vec<f32> = gs.iter().map(|&v| ps_sigmoid_f32(v)).collect();

            let dc_out = if need[0] {
                let mut dc = crate::cpu::alloc_zeroed(total);
                let run_plane = |pl: usize, dc_p: &mut [f32]| {
                    let bi = pl / c;
                    let ci = pl % c;
                    let a = alphas[ci];
                    let g_b = &gates[bi * hw..(bi + 1) * hw];
                    let z_p = &cs[pl * hw..(pl + 1) * hw];
                    let dy_p = &dys[pl * hw..(pl + 1) * hw];
                    for y in 0..h {
                        let row = y * w;
                        for x in 0..w {
                            let idx = row + x;
                            let (_, win) = ps_window_argmax(z_p, h, w, y, x);
                            let dy = dy_p[idx];
                            let w_p = a * g_b[idx];
                            if win == idx && w_p.is_finite() {
                                dc_p[idx] += dy;
                            } else {
                                dc_p[idx] += dy * (1.0 + w_p);
                                dc_p[win] -= dy * w_p;
                            }
                        }
                    }
                };
                run_ps_chunks(&mut dc, hw, total >= crate::cpu::PAR_MIN && b * c > 1, &run_plane);
                Some(dc)
            } else {
                None
            };

            let da_out = if need[1] {
                let mut per_plane = vec![0.0f32; b * c];
                let run_alpha = |pl: usize, slot: &mut [f32]| {
                    let bi = pl / c;
                    let g_b = &gates[bi * hw..(bi + 1) * hw];
                    let z_p = &cs[pl * hw..(pl + 1) * hw];
                    let dy_p = &dys[pl * hw..(pl + 1) * hw];
                    let mut sum = 0.0f32;
                    for y in 0..h {
                        let row = y * w;
                        for x in 0..w {
                            let idx = row + x;
                            let (m, _) = ps_window_argmax(z_p, h, w, y, x);
                            sum -= (dy_p[idx] * g_b[idx]) * (m - z_p[idx]);
                        }
                    }
                    slot[0] = sum;
                };
                run_ps_chunks(&mut per_plane, 1, total >= crate::cpu::PAR_MIN && b * c > 1, &run_alpha);
                let mut da = vec![0.0f32; c];
                for ci in 0..c {
                    let mut s = 0.0f32;
                    for bi in 0..b {
                        s += per_plane[bi * c + ci];
                    }
                    da[ci] = s * ps_sigmoid_f32(als[ci]);
                }
                Some(da)
            } else {
                None
            };

            let dg_out = if need[2] {
                let mut dg = crate::cpu::alloc_zeroed(b * hw);
                let run_batch = |bi: usize, dg_b: &mut [f32]| {
                    let g_b = &gates[bi * hw..(bi + 1) * hw];
                    for (ci, &a) in alphas.iter().enumerate() {
                        let pl = bi * c + ci;
                        let z_p = &cs[pl * hw..(pl + 1) * hw];
                        let dy_p = &dys[pl * hw..(pl + 1) * hw];
                        for y in 0..h {
                            let row = y * w;
                            for x in 0..w {
                                let idx = row + x;
                                let (m, _) = ps_window_argmax(z_p, h, w, y, x);
                                dg_b[idx] -= (dy_p[idx] * a) * (m - z_p[idx]);
                            }
                        }
                    }
                    for idx in 0..hw {
                        let g = g_b[idx];
                        dg_b[idx] *= g * (1.0 - g);
                    }
                };
                run_ps_chunks(&mut dg, hw, total >= crate::cpu::PAR_MIN && b > 1, &run_batch);
                Some(dg)
            } else {
                None
            };

            Ok((dc_out, da_out, dg_out))
        },
    )?;

    let dc = dc_v
        .map(|v| Tensor::from_storage(Storage::Cpu(CpuStorage::F32(v)), cls.shape().clone()))
        .transpose()?;
    let da =
        da_v.map(|v| Tensor::from_storage(Storage::Cpu(CpuStorage::F32(v)), Shape::new(&[c]))).transpose()?;
    let dg = dg_v
        .map(|v| Tensor::from_storage(Storage::Cpu(CpuStorage::F32(v)), gate_logit.shape().clone()))
        .transpose()?;
    Ok(grads![dc, da, dg])
}

fn peak_suppress_composite(cls: &Tensor, alpha_raw: &Tensor, gate_logit: &Tensor) -> Result<Tensor> {
    let (_, c, _, _) = cls.dims4()?;
    let cls_dt = cls.dtype();
    let z = cast_dtype(cls.clone(), DType::F32)?;
    let a = cast_dtype(alpha_raw.clone(), DType::F32)?.softplus()?.reshape([1, c, 1, 1])?;
    let g = cast_dtype(gate_logit.clone(), DType::F32)?.sigmoid()?;
    cast_dtype(z.sub(&z.max_pool2d(3, 1, 1)?.sub(&z)?.mul(&g)?.mul(&a)?)?, cls_dt)
}

fn peak_suppress_backward_composite(
    cls: &Tensor,
    alpha_raw: &Tensor,
    gate_logit: &Tensor,
    grad: &Tensor,
    need: [bool; 3],
) -> Result<SmallVec<[Option<Tensor>; 2]>> {
    let (_, c, _, _) = cls.dims4()?;
    let g32 = to_f32_detached(grad)?;
    let [dc32, da32, dg32] = crate::with_grad(|| -> Result<[Option<Tensor>; 3]> {
        let (mut z, mut a, mut gl) =
            (to_f32_detached(cls)?, to_f32_detached(alpha_raw)?, to_f32_detached(gate_logit)?);
        if need[0] {
            z = z.requires_grad_();
        }
        if need[1] {
            a = a.requires_grad_();
        }
        if need[2] {
            gl = gl.requires_grad_();
        }
        let y = z.sub(
            &z.max_pool2d(3, 1, 1)?
                .sub(&z)?
                .mul(&gl.sigmoid()?)?
                .mul(&a.softplus()?.reshape([1, c, 1, 1])?)?,
        )?;
        let mut gm = y.backward_with_consuming(&g32)?;
        Ok([
            need[0].then(|| gm.remove(&z)).flatten(),
            need[1].then(|| gm.remove(&a)).flatten(),
            need[2].then(|| gm.remove(&gl)).flatten(),
        ])
    })?;
    Ok(grads![
        dc32.map(|v| cast_dtype(v, cls.dtype())).transpose()?,
        da32.map(|v| cast_dtype(v, alpha_raw.dtype())).transpose()?,
        dg32.map(|v| cast_dtype(v, gate_logit.dtype())).transpose()?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::test_mock::assert_close;
    use crate::rng::Rng;
    use crate::testing::{GradCheck, grad_check_with};

    #[test]
    fn peak_suppress_cpu_matches_composite_and_grad_check() {
        let mut rng = Rng::seed(707);
        for (b, c, h, w) in [(1, 1, 1, 1), (1, 3, 1, 5), (1, 3, 5, 1), (2, 4, 7, 9)] {
            let cls = Tensor::rand_uniform([b, c, h, w], -3.0, 3.0, &mut rng);
            let alpha = Tensor::rand_uniform([c], -2.0, 2.0, &mut rng);
            let gate = Tensor::rand_uniform([b, 1, h, w], -2.5, 2.5, &mut rng);
            let dy = Tensor::rand_uniform([b, c, h, w], -1.0, 1.0, &mut rng);

            let (c1, a1, g1) = (
                cls.detach().requires_grad_(),
                alpha.detach().requires_grad_(),
                gate.detach().requires_grad_(),
            );
            let y1 = c1.peak_suppress(&a1, &g1).unwrap();
            let gs1 = y1.backward_with(&dy).unwrap();
            let (c2, a2, g2) = (
                cls.detach().requires_grad_(),
                alpha.detach().requires_grad_(),
                gate.detach().requires_grad_(),
            );
            let y2 = peak_suppress_composite(&c2, &a2, &g2).unwrap();
            let gs2 = y2.backward_with(&dy).unwrap();

            assert_close(&y1, &y2, 1e-5, "ps_fwd");
            for (g, w, tag) in [
                (gs1.get(&c1).unwrap(), gs2.get(&c2).unwrap(), "ps_dc"),
                (gs1.get(&a1).unwrap(), gs2.get(&a2).unwrap(), "ps_da"),
                (gs1.get(&g1).unwrap(), gs2.get(&g2).unwrap(), "ps_dg"),
            ] {
                assert_close(g, w, 1e-5, tag);
            }
        }
        let cls = Tensor::rand_uniform([2, 3, 5, 5], -2.0, 2.0, &mut rng);
        let alpha = Tensor::from_slice(&[-4.0f32, 0.54132485, 5.0], [3]).unwrap();
        let gate = Tensor::rand_uniform([2, 1, 5, 5], -3.0, 3.0, &mut rng);
        grad_check_with(
            |v| v[0].peak_suppress(&v[1], &v[2]),
            &[cls, alpha, gate],
            &GradCheck { eps: 1e-3, atol: 1e-3, rtol: 1e-2, max_checks: 40, seed: 13 },
        )
        .unwrap();
    }

    #[test]
    fn peak_suppress_cpu_ties_nan_and_zero_dim() {
        let cls =
            Tensor::from_slice(&[2.0f32, 2.0, 1.0, 2.0, 0.5, 2.0, 0.0, 1.0, 2.0], [1, 1, 3, 3]).unwrap();
        let alpha = Tensor::from_slice(&[1.2f32], [1]).unwrap();
        let gate = Tensor::from_slice(&[0.3f32; 9], [1, 1, 3, 3]).unwrap();
        let dy =
            Tensor::from_slice(&[1.0f32, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0], [1, 1, 3, 3]).unwrap();
        let (c1, a1, g1) =
            (cls.detach().requires_grad_(), alpha.detach().requires_grad_(), gate.detach().requires_grad_());
        let gs1 = c1.peak_suppress(&a1, &g1).unwrap().backward_with(&dy).unwrap();
        let (c2, a2, g2) =
            (cls.detach().requires_grad_(), alpha.detach().requires_grad_(), gate.detach().requires_grad_());
        let gs2 = peak_suppress_composite(&c2, &a2, &g2).unwrap().backward_with(&dy).unwrap();
        for (a, b, tag) in [
            (gs1.get(&c1).unwrap(), gs2.get(&c2).unwrap(), "tie dc"),
            (gs1.get(&a1).unwrap(), gs2.get(&a2).unwrap(), "tie da"),
            (gs1.get(&g1).unwrap(), gs2.get(&g2).unwrap(), "tie dg"),
        ] {
            assert_close(a, b, 1e-5, tag);
        }
        let mut v = vec![1.0f32; 9];
        v[4] = f32::NAN;
        assert!(
            Tensor::from_vec(v, [1, 1, 3, 3])
                .unwrap()
                .peak_suppress(&alpha, &gate)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|x| x.is_nan())
        );
        let (z_cls, z_a, z_g) = (
            Tensor::zeros([0, 3, 4, 4]).requires_grad_(),
            Tensor::from_slice(&[0.5f32; 3], [3]).unwrap().requires_grad_(),
            Tensor::zeros([0, 1, 4, 4]).requires_grad_(),
        );
        let z_out = z_cls.peak_suppress(&z_a, &z_g).unwrap();
        assert_eq!(
            (
                z_out.dims(),
                z_out
                    .backward_with(&Tensor::zeros([0, 3, 4, 4]))
                    .unwrap()
                    .get(&z_a)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
            ),
            (&[0, 3, 4, 4][..], vec![0.0; 3])
        );
    }
}
