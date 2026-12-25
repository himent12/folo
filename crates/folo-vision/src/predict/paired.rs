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

    pub(super) fn run_chunks_hflip(
        &self,
        imgs: &[&Image],
        rect: bool,
        target: [u32; 2],
        edges: bool,
    ) -> Result<Vec<Prediction>> {
        self.check_edge_table(edges)?;
        if imgs.is_empty() {
            return Ok(Vec::new());
        }
        for img in imgs {
            check_image(img)?;
        }
        let final_nms = self.nms_config(None);
        let view = ViewPair::view_nms(&final_nms);
        let ov = NmsOverride {
            conf: Some(ConfOverride {
                conf: view.conf,
                conf_inclusive: view.conf_inclusive,
                per_class_conf: view.per_class_conf,
            }),
            max_det: Some(view.max_det),
        };
        let inv_n = 1. / imgs.len() as f64;
        let mut timing = [0.0f64; 3];
        let (mut orig, flipped) = if !edges && !self.device().is_cpu() {
            let (mut batch, up_ms) = ScaledViews::new(self, imgs, 2)?;
            timing[0] += up_ms * inv_n;
            let s0 = Instant::now();
            let orig = batch.run_canvas(rect, target, &ov, false)?;
            add_preds_timing(&mut timing, &orig, ms(s0) * inv_n);
            let s1 = Instant::now();
            let flipped = batch.run_canvas(rect, target, &ov, true)?;
            add_preds_timing(&mut timing, &flipped, ms(s1) * inv_n);
            (orig, flipped)
        } else {
            let s0 = Instant::now();
            let orig = self.run_chunks(imgs, rect, target, Some(&ov), false, edges)?;
            add_preds_timing(&mut timing, &orig, ms(s0) * inv_n);
            let s1 = Instant::now();
            let flipped = self.run_chunks(imgs, rect, target, Some(&ov), true, edges)?;
            add_preds_timing(&mut timing, &flipped, ms(s1) * inv_n);
            (orig, flipped)
        };
        let t_merge = Instant::now();
        for (a, b) in orig.iter_mut().zip(&flipped) {
            a.detections = merge_hflip(&a.detections, &b.detections, [a.width, a.height], &final_nms);
        }
        timing[2] += ms(t_merge) * inv_n;
        let timing = Timing::new(timing[0], timing[1], timing[2]);
        for p in &mut orig {
            p.timing = timing;
        }
        Ok(orig)
    }

    fn predict_views(&self, imgs: &[Image], views: ViewSet) -> Result<(Vec<Prediction>, Vec<Option<usize>>)> {
        self.check_edge_table(false)?;
        if self.cfg.tta_hflip {
            return self.predict_views_hflip(imgs, views);
        }
        if imgs.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        for img in imgs {
            check_image(img)?;
        }

        let final_nms = self.nms_config(None);
        let view = ViewPair::view_nms(&final_nms);
        let ov = NmsOverride {
            conf: Some(ConfOverride {
                conf: view.conf,
                conf_inclusive: view.conf_inclusive,
                per_class_conf: view.per_class_conf,
            }),
            max_det: Some(view.max_det),
        };
        let refs: Vec<_> = imgs.iter().collect();
        let inv_n = 1. / imgs.len() as f64;
        let (mut batch, upload_ms) = ScaledViews::new(self, &refs, views.count())?;
        let mut timing = [upload_ms * inv_n, 0., 0.];
        let mut passes = Vec::with_capacity(views.count());
        let fixed = views.fixed_count();
        for (side, mirror) in views.iter().take(fixed) {
            let start = Instant::now();
            let results = batch.run(false, side, &ov, mirror.is_some())?;
            add_preds_timing(&mut timing, &results, ms(start) * inv_n);
            passes.push(results);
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
        for p in &mut output {
            p.timing = Timing::new(timing[0], timing[1], timing[2]);
        }
        Ok((output, used))
    }

    fn predict_views_hflip(
        &self,
        imgs: &[Image],
        views: ViewSet,
    ) -> Result<(Vec<Prediction>, Vec<Option<usize>>)> {
        if imgs.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        for img in imgs {
            check_image(img)?;
        }

        let final_nms = self.nms_config(None);
        let view_nms = ViewPair::view_nms(&final_nms);
        let ov = NmsOverride {
            conf: Some(ConfOverride {
                conf: view_nms.conf,
                conf_inclusive: view_nms.conf_inclusive,
                per_class_conf: view_nms.per_class_conf.clone(),
            }),
            max_det: Some(view_nms.max_det),
        };
        let refs: Vec<_> = imgs.iter().collect();
        let inv_n = 1. / imgs.len() as f64;
        let (mut batch, upload_ms) = ScaledViews::new(self, &refs, views.count() * 2)?;
        let mut timing = [upload_ms * inv_n, 0., 0.];
        let fixed = views.fixed_count();
        let mut passes: Vec<(Vec<Prediction>, Vec<Prediction>)> = Vec::with_capacity(fixed);
        for (side, _) in views.iter().take(fixed) {
            let s0 = Instant::now();
            let orig = batch.run(false, side, &ov, false)?;
            add_preds_timing(&mut timing, &orig, ms(s0) * inv_n);
            let s1 = Instant::now();
            let flip = batch.run(false, side, &ov, true)?;
            add_preds_timing(&mut timing, &flip, ms(s1) * inv_n);
            passes.push((orig, flip));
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
        let mut output = Vec::with_capacity(imgs.len());
        for (i, img) in imgs.iter().enumerate() {
            let size = [img.width, img.height];
            let pick = |slot: usize, flip_orient: bool| -> Option<&[Detection]> {
                let want_mirror = (slot % 2 == 1) ^ flip_orient;
                if slot < fixed {
                    let pair = &passes[slot];
                    Some(if want_mirror { &pair.1[i].detections } else { &pair.0[i].detections })
                } else if used[i] == Some(slot) {
                    let pair = extra[i].as_ref().expect("chosen view");
                    Some(if want_mirror { &pair.1.detections } else { &pair.0.detections })
                } else {
                    None
                }
            };
            let dets_a =
                views.merge(pick(0, false).expect("first view"), |k| pick(k, false), size, &view_nms);
            let dets_b = views.merge(pick(0, true).expect("first view"), |k| pick(k, true), size, &view_nms);
            let detections = merge_hflip(&dets_a, &dets_b, size, &final_nms);
            output.push(Prediction {
                width: img.width,
                height: img.height,
                detections,
                timing: Timing::default(),
            });
        }
        timing[2] += ms(start) * inv_n;
        let timing = Timing::new(timing[0], timing[1], timing[2]);
        for p in &mut output {
            p.timing = timing;
        }
        Ok((output, used))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelConfig;

    #[test]
    fn resident_pair_matches_separate_uploads_with_odd_padding() {
        let Ok(dev) = folo_gpu::init() else { return };
        let Some(ctx) = folo_gpu::context_for(dev) else { return };
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            return;
        }
        let _guard = folo_core::no_grad();
        let mut model =
            FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap().fused_eval_clone().unwrap();
        model.to_device(dev).unwrap();
        // This confidence and cap are unchanged by view_nms, so the old
        // path with a separate reflection after each resize is a control.
        let cfg = PredictConfig { imgsz: 64, conf: 0., max_det: 128, ..Default::default() };
        let pred = Predictor::new(model, cfg).unwrap();
        let images = [(53, 96), (83, 41)].map(|(w, h)| {
            let data = (0..w * h * 3).map(|i| (i * 37 + i / 7) as u8).collect();
            Image::from_raw(w, h, data).unwrap()
        });
        let refs = images.iter().collect::<Vec<_>>();
        let pair = ViewPair::new(64, 96).unwrap();
        let left = pred.run_view(&refs, false, 64, None, false).unwrap();
        let right = pred.run_view(&refs, false, 96, None, true).unwrap();
        let got = pred.predict_batch_paired(&images, 96).unwrap();
        assert_eq!(got.len(), images.len());
        for (i, p) in got.iter().enumerate() {
            let a = &left[i];
            let b = &right[i];
            let expected =
                pair.merge(&a.detections, &b.detections, [a.width, a.height], &pred.nms_config(None));
            assert!(!expected.is_empty());
            assert_eq!(p.detections, expected);
        }
    }

    #[test]
    fn adaptive_last_pass_selects_the_same_host_and_resident_inputs() {
        let _guard = folo_core::no_grad();
        let images = [(53, 96), (71, 51), (83, 41)].map(|(w, h)| {
            let data = (0..w * h * 3).map(|i| (i * 37 + i / 7) as u8).collect();
            Image::from_raw(w, h, data).unwrap()
        });
        let refs = images.iter().collect::<Vec<_>>();
        let gpu = folo_gpu::init().ok().filter(|&dev| {
            folo_gpu::context_for(dev).is_some_and(|ctx| {
                ctx.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok()
            })
        });
        for device in std::iter::once(folo_core::Device::Cpu).chain(gpu) {
            let mut model =
                FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap().fused_eval_clone().unwrap();
            model.to_device(device).unwrap();
            let cfg = PredictConfig { imgsz: 64, conf: 0., max_det: 128, ..Default::default() };
            let pred = Predictor::new(model, cfg).unwrap();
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
                assert_eq!((a.width, a.height), (b.width, b.height));
                assert!(!a.detections.is_empty());
                assert_eq!(a.detections, b.detections);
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
