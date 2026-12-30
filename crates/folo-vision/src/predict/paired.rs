//! Two to four square views with reciprocal object matching.

use super::*;
use crate::tile::check_image;
use crate::tta::{
    ScaledViews,
    paired::{LIMIT, ViewPair, ViewSet, merge_hflip},
};

impl Predictor {
    /// Predict one image with an extra mirrored view at `mirrored_imgsz`.
    /// Both views use square letterboxes, regardless of `rect`. The extra
    /// size must be a multiple of 32 in 32..=8192. See `docs/notes/paired-views.md`.
    pub fn predict_paired(&self, img: &Image, mirrored_imgsz: u32) -> Result<Prediction> {
        Ok(self.predict_batch_paired(std::slice::from_ref(img), mirrored_imgsz)?.pop().expect("one image"))
    }

    /// Like [`Self::predict_paired`] for a batch in input order. The views
    /// run sequentially, splitting the batch on GPU buffer or memory limits.
    pub fn predict_batch_paired(&self, imgs: &[Image], mirrored_imgsz: u32) -> Result<Vec<Prediction>> {
        self.predict_views(imgs, ViewSet::paired(self.cfg.imgsz, mirrored_imgsz)?).map(|(preds, _)| preds)
    }

    /// Predict one image at four square sizes, mirroring the second and fourth
    /// views. Each side must be a multiple of 32 in 32..=8192. The supplied
    /// sizes replace the predictor's normal size. See `docs/notes/pyramid-views.md`.
    pub fn predict_pyramid(&self, img: &Image, sides: [u32; 4]) -> Result<Prediction> {
        Ok(self.predict_batch_pyramid(std::slice::from_ref(img), sides)?.pop().expect("one image"))
    }

    /// Like [`Self::predict_pyramid`] for a batch. Each view can split
    /// the batch independently on GPU memory pressure. Preserves input order.
    pub fn predict_batch_pyramid(&self, imgs: &[Image], sides: [u32; 4]) -> Result<Vec<Prediction>> {
        self.predict_views(imgs, ViewSet::pyramid(sides)?).map(|(preds, _)| preds)
    }

    /// Predict with a learned confidence and edge adjustment after four-view matching.
    /// Fitted to FOLO-n COCO v6 with sides [576, 640, 832, 1152], SEBF and DFL-Rank.
    /// Keeps the configured head, scoring and fusion. See `docs/notes/pyramid-readout.md`.
    pub fn predict_refined_pyramid(&self, img: &Image, sides: [u32; 4]) -> Result<Prediction> {
        Ok(self.predict_batch_refined_pyramid(std::slice::from_ref(img), sides)?.pop().expect("one image"))
    }

    /// Like [`Self::predict_refined_pyramid`] for a batch in input order. Each image has
    /// its own set of proposals. All four views use square letterboxes.
    pub fn predict_batch_refined_pyramid(&self, imgs: &[Image], sides: [u32; 4]) -> Result<Vec<Prediction>> {
        self.predict_views(imgs, ViewSet::refined_pyramid(sides)?).map(|(preds, _)| preds)
    }

    /// Like [`Self::predict_refined_pyramid`], with a selective fourth pass.
    /// The fourth side must exceed all three others. Returns the prediction
    /// and whether the model ran the fourth pass. Tuned for FOLO-n COCO v6.
    pub fn predict_adaptive_pyramid(&self, img: &Image, sides: [u32; 4]) -> Result<(Prediction, bool)> {
        let (mut predictions, mut used) =
            self.predict_batch_adaptive_pyramid(std::slice::from_ref(img), sides)?;
        Ok((predictions.pop().expect("one image"), used.pop().expect("one decision")))
    }

    /// Return predictions and fourth-pass decisions, both in input order.
    /// Each decision depends only on the first two views of that image.
    pub fn predict_batch_adaptive_pyramid(
        &self,
        imgs: &[Image],
        sides: [u32; 4],
    ) -> Result<(Vec<Prediction>, Vec<bool>)> {
        let (images, extra) = self.predict_views(imgs, ViewSet::adaptive_pyramid(sides)?)?;
        Ok((images, extra.into_iter().map(|slot| slot.is_some()).collect()))
    }

    /// Evaluate the smallest square first and choose exactly one more
    /// scale per image. Supply four strictly increasing sides. Positions
    /// two and four are mirrored. Returns the chosen second side in pixels.
    pub fn predict_adaptive_pair(&self, img: &Image, sides: [u32; 4]) -> Result<(Prediction, u32)> {
        let (mut output, mut sizes) = self.predict_batch_adaptive_pair(std::slice::from_ref(img), sides)?;
        Ok((output.pop().expect("one image"), sizes.pop().expect("one size")))
    }

    /// Like [Self::predict_adaptive_pair] with predictions and chosen
    /// sizes in input order, including when different images use different scales.
    pub fn predict_batch_adaptive_pair(
        &self,
        imgs: &[Image],
        sides: [u32; 4],
    ) -> Result<(Vec<Prediction>, Vec<u32>)> {
        let (predictions, extra) = self.predict_views(imgs, ViewSet::adaptive_pair(sides)?)?;
        let chosen = extra.into_iter().map(|s| sides[s.expect("one follow-up view")]).collect();
        Ok((predictions, chosen))
    }

    fn view_nms_override(&self) -> Result<(NmsConfig, NmsConfig, NmsOverride)> {
        let final_nms = self.nms_config(None)?;
        let view_nms = ViewPair::view_nms(&final_nms);
        let ov = NmsOverride {
            conf: Some(ConfOverride {
                conf: view_nms.conf,
                conf_inclusive: view_nms.conf_inclusive,
                per_class_conf: view_nms.per_class_conf.clone(),
            }),
            max_det: Some(view_nms.max_det),
        };
        Ok((final_nms, view_nms, ov))
    }

    fn set_shared_timing(preds: &mut [Prediction], timing: [f64; 3]) {
        let t = Timing::new(timing[0], timing[1], timing[2]);
        preds.iter_mut().for_each(|p| p.timing = t);
    }

    fn timed_pass(
        timing: &mut [f64; 3],
        inv_n: f64,
        run: impl FnOnce() -> Result<Vec<Prediction>>,
    ) -> Result<Vec<Prediction>> {
        let start = Instant::now();
        let out = run()?;
        add_preds_timing(timing, &out, ms(start) * inv_n);
        Ok(out)
    }

    fn timed_pair(
        timing: &mut [f64; 3],
        inv_n: f64,
        mut run: impl FnMut(bool) -> Result<Vec<Prediction>>,
    ) -> Result<(Vec<Prediction>, Vec<Prediction>)> {
        let orig = Self::timed_pass(timing, inv_n, || run(false))?;
        let flip = Self::timed_pass(timing, inv_n, || run(true))?;
        Ok((orig, flip))
    }

    pub(super) fn run_chunks_hflip(
        &self,
        imgs: &[ImageView<'_>],
        rect: bool,
        target: [u32; 2],
        edges: bool,
    ) -> Result<Vec<Prediction>> {
        self.check_edge_table(edges)?;
        if imgs.is_empty() {
            return Ok(Vec::new());
        }
        imgs.iter().try_for_each(ImageView::check)?;
        let (final_nms, _, ov) = self.view_nms_override()?;
        let (inv_n, mut timing) = (1. / imgs.len() as f64, [0.0f64; 3]);
        let (mut orig, flipped) = if !edges && !self.device().is_cpu() {
            // Both views sample one upload, which `ScaledViews` makes from images.
            let start = Instant::now();
            let images: Vec<_> = imgs.iter().map(ImageView::image).collect();
            let refs: Vec<&Image> = images.iter().map(AsRef::as_ref).collect();
            let copy_ms = ms(start);
            let (mut batch, up_ms) = ScaledViews::new(self, &refs, 2)?;
            timing[0] += (copy_ms + up_ms) * inv_n;
            Self::timed_pair(&mut timing, inv_n, |m| batch.run_canvas(rect, target, &ov, m))?
        } else {
            Self::timed_pair(&mut timing, inv_n, |m| {
                self.run_chunks(imgs, rect, target, Some(&ov), m, edges)
            })?
        };
        let t_merge = Instant::now();
        for (a, b) in orig.iter_mut().zip(&flipped) {
            a.detections = merge_hflip(&a.detections, &b.detections, [a.width, a.height], &final_nms);
        }
        timing[2] += ms(t_merge) * inv_n;
        Self::set_shared_timing(&mut orig, timing);
        Ok(orig)
    }

    fn predict_views(&self, imgs: &[Image], views: ViewSet) -> Result<(Vec<Prediction>, Vec<Option<usize>>)> {
        self.check_edge_table(false)?;
        if imgs.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        imgs.iter().try_for_each(check_image)?;
        if self.cfg.tta_hflip {
            return self.predict_views_hflip(imgs, views);
        }
        let (final_nms, _, ov) = self.view_nms_override()?;
        let (refs, inv_n) = (imgs.iter().collect::<Vec<_>>(), 1. / imgs.len() as f64);
        let (mut batch, upload_ms) = ScaledViews::new(self, &refs, views.count())?;
        let (mut timing, mut passes, fixed) =
            ([upload_ms * inv_n, 0., 0.], Vec::with_capacity(views.count()), views.fixed_count());
        for (side, mirror) in views.iter().take(fixed) {
            passes.push(Self::timed_pass(&mut timing, inv_n, || {
                batch.run(false, side, &ov, mirror.is_some())
            })?);
        }
        let (used, extra) = if let Some(depth) = views.decide_after() {
            let start = Instant::now();
            let used: Vec<_> = passes[0]
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    let candidates =
                        passes[..depth].iter().flat_map(|p| p[i].detections.iter().take(LIMIT).copied());
                    views.select(candidates, [a.width, a.height])
                })
                .collect();
            timing[2] += ms(start) * inv_n;
            let start = Instant::now();
            let extra = batch.finish_selected(&used, views, &ov)?;
            add_preds_timing(&mut timing, extra.iter().flatten(), ms(start) * inv_n);
            (used, extra)
        } else {
            drop(batch);
            (Vec::new(), Vec::new())
        };
        let start = Instant::now();
        let mut passes = passes.into_iter();
        let mut output = passes.next().expect("first view");
        for (i, x) in output.iter_mut().enumerate() {
            let other = |slot: usize| {
                if slot < fixed {
                    Some(passes.as_slice()[slot - 1][i].detections.as_slice())
                } else if used[i] == Some(slot) {
                    Some(extra[i].as_ref().expect("chosen view").detections.as_slice())
                } else {
                    None
                }
            };
            x.detections = views.merge(&x.detections, other, [x.width, x.height], &final_nms);
        }
        timing[2] += ms(start) * inv_n;
        Self::set_shared_timing(&mut output, timing);
        Ok((output, used))
    }

    fn predict_views_hflip(
        &self,
        imgs: &[Image],
        views: ViewSet,
    ) -> Result<(Vec<Prediction>, Vec<Option<usize>>)> {
        let (final_nms, view_nms, ov) = self.view_nms_override()?;
        let (refs, inv_n) = (imgs.iter().collect::<Vec<_>>(), 1. / imgs.len() as f64);
        let (mut batch, upload_ms) = ScaledViews::new(self, &refs, views.count() * 2)?;
        let (mut timing, fixed) = ([upload_ms * inv_n, 0., 0.], views.fixed_count());
        let mut passes: Vec<(Vec<Prediction>, Vec<Prediction>)> = Vec::with_capacity(fixed);
        for (side, _) in views.iter().take(fixed) {
            passes.push(Self::timed_pair(&mut timing, inv_n, |flip| batch.run(false, side, &ov, flip))?);
        }
        let (used, extra) = if let Some(depth) = views.decide_after() {
            let start = Instant::now();
            let passes_ref = passes.as_slice();
            let used: Vec<_> = passes_ref[0]
                .0
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    let size = [a.width, a.height];
                    let pick_prefix = |flip_orient: bool| {
                        (0..depth).flat_map(move |slot| {
                            let want_mirror = (slot % 2 == 1) ^ flip_orient;
                            let p = if want_mirror { &passes_ref[slot].1[i] } else { &passes_ref[slot].0[i] };
                            p.detections.iter().take(LIMIT).copied()
                        })
                    };
                    views.select(pick_prefix(false), size).max(views.select(pick_prefix(true), size))
                })
                .collect();
            timing[2] += ms(start) * inv_n;
            let start = Instant::now();
            let extra = batch.finish_selected_hflip(&used, views, &ov)?;
            add_preds_timing(
                &mut timing,
                extra.iter().flatten().flat_map(|(a, b)| [a, b]),
                ms(start) * inv_n,
            );
            (used, extra)
        } else {
            drop(batch);
            (Vec::new(), Vec::new())
        };
        let start = Instant::now();
        let mut output: Vec<Prediction> = imgs
            .iter()
            .enumerate()
            .map(|(i, img)| {
                let pick = |slot: usize, flip_orient: bool| -> Option<&[Detection]> {
                    let want_mirror = (slot % 2 == 1) ^ flip_orient;
                    if slot < fixed {
                        Some(if want_mirror {
                            &passes[slot].1[i].detections
                        } else {
                            &passes[slot].0[i].detections
                        })
                    } else if used[i] == Some(slot) {
                        let pair = extra[i].as_ref().expect("chosen view");
                        Some(if want_mirror { &pair.1.detections } else { &pair.0.detections })
                    } else {
                        None
                    }
                };
                Prediction {
                    width: img.width,
                    height: img.height,
                    detections: views.merge_hflip(pick, [img.width, img.height], &view_nms, &final_nms),
                    timing: Timing::default(),
                }
            })
            .collect();
        timing[2] += ms(start) * inv_n;
        Self::set_shared_timing(&mut output, timing);
        Ok((output, used))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelConfig;

    fn synth_img((w, h): (u32, u32)) -> Image {
        Image::from_raw(w, h, (0..w * h * 3).map(|i| (i * 37 + i / 7) as u8).collect()).unwrap()
    }

    fn test_pred(dev: folo_core::Device) -> Predictor {
        let mut model =
            FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap().fused_eval_clone().unwrap();
        model.to_device(dev).unwrap();
        Predictor::new(model, PredictConfig { imgsz: 64, conf: 0., max_det: 128, ..Default::default() })
            .unwrap()
    }

    #[test]
    fn resident_pair_matches_separate_uploads_with_odd_padding() {
        let Some(dev) = crate::test_util::test_gpu() else { return };
        let _guard = folo_core::no_grad();
        // This confidence and cap are unchanged by view_nms, so the old
        // path with a separate reflection after each resize is a control.
        let pred = test_pred(dev);
        let images = [(53, 96), (83, 41)].map(synth_img);
        let refs = images.iter().collect::<Vec<_>>();
        let pair = ViewPair::new(64, 96).unwrap();
        let left = pred.run_view(&refs, false, 64, None, false).unwrap();
        let right = pred.run_view(&refs, false, 96, None, true).unwrap();
        let got = pred.predict_batch_paired(&images, 96).unwrap();
        assert_eq!(got.len(), images.len());
        for (i, p) in got.iter().enumerate() {
            let (a, b) = (&left[i], &right[i]);
            let expected = pair.merge(
                &a.detections,
                &b.detections,
                [a.width, a.height],
                &pred.nms_config(None).unwrap(),
            );
            assert!(!expected.is_empty() && p.detections == expected);
        }
    }

    #[test]
    fn adaptive_last_pass_selects_the_same_host_and_resident_inputs() {
        let _guard = folo_core::no_grad();
        let images = [(53, 96), (71, 51), (83, 41)].map(synth_img);
        let refs = images.iter().collect::<Vec<_>>();
        for device in std::iter::once(folo_core::Device::Cpu).chain(crate::test_util::test_gpu()) {
            let pred = test_pred(device);
            let run = |choice: &[Option<usize>], views| {
                ScaledViews::new(&pred, &refs, 4)
                    .unwrap()
                    .0
                    .finish_selected(choice, views, &NmsOverride::default())
                    .unwrap()
            };
            let views = ViewSet::adaptive_pyramid([32, 64, 64, 96]).unwrap();
            assert!(run(&[None; 3], views).iter().all(Option::is_none));
            let selected: Vec<_> = run(&[Some(3), None, Some(3)], views).into_iter().flatten().collect();
            let expected = pred.run_view(&[refs[0], refs[2]], false, 96, None, true).unwrap();
            assert_eq!(selected.len(), 2);
            for (a, b) in selected.iter().zip(&expected) {
                assert!(
                    (a.width, a.height) == (b.width, b.height)
                        && !a.detections.is_empty()
                        && a.detections == b.detections
                );
            }
            let views = ViewSet::adaptive_pair([32, 64, 96, 128]).unwrap();
            let choices = [Some(2), Some(1), Some(3)];
            let mixed = run(&choices, views);
            for (i, slot) in choices.into_iter().enumerate() {
                let (side, mirror) = views.iter().nth(slot.unwrap()).unwrap();
                let direct = pred.run_view(&[refs[i]], false, side, None, mirror.is_some()).unwrap();
                assert_eq!(mixed[i].as_ref().unwrap().detections, direct[0].detections);
            }
        }
    }
}
