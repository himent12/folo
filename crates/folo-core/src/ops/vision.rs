//! Detector pre- and post-processing behind optional `Backend` hooks (`Ok(None)` when unsupported).

use smallvec::SmallVec;

use super::{opt_unsupported, with_views_dyn};
use crate::backend::{ClassSites, DETECT_RECORD_WORDS, DetectDecode, LetterboxImage, SiteLevel};
use crate::{DType, Error, Result, Shape, Storage, Tensor};

fn wrap_opt(r: Result<Storage>, shape: impl FnOnce() -> Shape, op: &'static str) -> Result<Option<Tensor>> {
    opt_unsupported(r)?.map(|s| Tensor::wrap(s, shape(), op)).transpose()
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
        const OP: &str = "detect_candidates";
        box_raw.check_float(OP)?;
        cls_raw.check_float_like(box_raw, OP)?;
        anchors.check_f32(OP)?;
        box_raw.check_same_device_all(&[cls_raw, anchors], OP)?;
        let bad = |t: &Tensor| Error::invalid_shape(OP, t.shape(), format!("does not match {p:?}"));
        let [b, r, a] = *box_raw.dims() else { return Err(bad(box_raw)) };
        if p.reg_max == 0 || r != 4 * p.reg_max || a == 0 {
            return Err(bad(box_raw));
        }
        if cls_raw.dims() != [b, p.num_classes, a] || p.num_classes == 0 {
            return Err(bad(cls_raw));
        }
        if anchors.dims() != [3, a] {
            return Err(bad(anchors));
        }
        let be = box_raw.backend()?;
        let r = with_views_dyn(&[box_raw, cls_raw, anchors], |v| be.detect_candidates(v[0], v[1], v[2], p));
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
}
