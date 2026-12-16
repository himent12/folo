//! Two to four square views with reciprocal object matching.

use super::*;
use crate::tile::check_image;
use crate::tta::{
    ScaledViews,
    paired::{LIMIT, ViewSet},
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

    fn predict_views(&self, imgs: &[Image], views: ViewSet) -> Result<(Vec<Prediction>, Vec<Option<usize>>)> {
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
            let results = batch.run(false, side, &ov, mirror)?;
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
        let left = pred.run_view(&refs, false, 64, None, None).unwrap();
        let right = pred.run_view(&refs, false, 96, None, Some(pair)).unwrap();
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
        let pair = ViewPair::new(64, 96).unwrap();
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
            let expected = pred.run_view(&[refs[0], refs[2]], false, 96, None, Some(pair)).unwrap();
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
                let direct = pred.run_view(&[refs[i]], false, side, None, mirror).unwrap();
                assert_eq!(mixed[i].as_ref().unwrap().detections, direct[0].detections);
            }
        }
    }
}
