//! Two square views, one mirrored, with reciprocal object matching.

use super::*;
use crate::tile::check_image;
use crate::tta::run_views_with_oom_fallback;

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
        let pair = ViewPair::new(self.cfg.imgsz, mirrored_imgsz)?;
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
        let start = Instant::now();
        let first = run_views_with_oom_fallback(&refs, &mut |c| {
            self.run_with_imgsz_override(c, false, self.cfg.imgsz, Some(&ov))
        })?;
        add_preds_timing(&mut timing, &first, ms(start) * inv_n);
        let start = Instant::now();
        let second = run_views_with_oom_fallback(&refs, &mut |c| {
            self.run_view(c, false, mirrored_imgsz, Some(&ov), Some(pair))
        })?;
        add_preds_timing(&mut timing, &second, ms(start) * inv_n);

        let start = Instant::now();
        let mut output = first;
        for (x, y) in output.iter_mut().zip(second) {
            x.detections = pair.merge(&x.detections, &y.detections, [x.width, x.height], &final_nms);
        }
        timing[2] += ms(start) * inv_n;
        for p in &mut output {
            p.timing = Timing::new(timing[0], timing[1], timing[2]);
        }
        Ok(output)
    }
}
