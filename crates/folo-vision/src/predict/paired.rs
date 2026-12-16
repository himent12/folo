//! Two or four square views with reciprocal object matching.

use super::*;
use crate::tile::check_image;
use crate::tta::{paired::ViewSet, run_views_with_oom_fallback};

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
        self.predict_views(imgs, ViewSet::paired(self.cfg.imgsz, mirrored_imgsz)?)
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
        self.predict_views(imgs, ViewSet::pyramid(sides)?)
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
        self.predict_views(imgs, ViewSet::refined_pyramid(sides)?)
    }

    fn predict_views(&self, imgs: &[Image], views: ViewSet) -> Result<Vec<Prediction>> {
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
        let refs: Vec<_> = imgs.iter().collect();
        let inv_n = 1. / imgs.len() as f64;
        let mut timing = [0.; 3];
        let mut passes = Vec::with_capacity(views.count());
        for (side, mirror) in views.iter() {
            let start = Instant::now();
            let results = run_views_with_oom_fallback(&refs, &mut |c| {
                self.run_view(c, false, side, Some(&ov), mirror)
            })?;
            add_preds_timing(&mut timing, &results, ms(start) * inv_n);
            passes.push(results);
        }
        let start = Instant::now();
        let mut passes = passes.into_iter();
        let mut output = passes.next().expect("first view");
        for (i, x) in output.iter_mut().enumerate() {
            let rest = passes.as_slice().iter().map(|batch| batch[i].detections.as_slice());
            x.detections = views.merge(&x.detections, rest, [x.width, x.height], &final_nms);
        }
        timing[2] += ms(start) * inv_n;
        for p in &mut output {
            p.timing = Timing::new(timing[0], timing[1], timing[2]);
        }
        Ok(output)
    }
}
