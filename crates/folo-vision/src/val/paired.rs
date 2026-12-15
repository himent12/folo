//! Only the postprocessed detections of one batch wait for their partner.
//! No dataset-wide prediction cache or unbounded device queue.

use folo_data::ImageMeta;
use rayon::prelude::*;

use super::unmap_box;
use crate::error::{Error, Result};
use crate::metrics::Truth;
use crate::nms::{Detection, NmsConfig};
use crate::tta::paired::ViewPair;

pub(super) struct Predicted {
    pub(super) dets: Vec<Vec<Detection>>,
    pub(super) meta: Vec<ImageMeta>,
    pub(super) truths: Vec<Vec<Truth>>,
}

impl Predicted {
    pub(super) fn join(mut self, other: Self, pair: ViewPair, nms: &NmsConfig) -> Result<Self> {
        if self.meta.len() != other.meta.len()
            || self.meta.len() != self.dets.len()
            || other.meta.len() != other.dets.len()
            || self.truths.len() != self.meta.len()
            || self
                .meta
                .iter()
                .zip(&other.meta)
                .any(|(x, y)| x.index != y.index || x.orig_size != y.orig_size)
        {
            return Err(Error::Dataset(
                "paired validation received different images for its two views".into(),
            ));
        }

        self.dets
            .par_iter_mut()
            .zip(other.dets)
            .zip(self.meta.par_iter_mut().zip(other.meta))
            .zip(self.truths.par_iter_mut())
            .for_each(|(((a, mut b), (meta, mirror)), truths)| {
                for d in a.iter_mut() {
                    d.bbox = unmap_box(meta, &d.bbox);
                }
                for d in &mut b {
                    d.bbox = unmap_box(&mirror, &pair.reflect_box(d.bbox));
                }
                *a = pair.merge(a, &b, meta.orig_size, nms);
                for t in truths {
                    t.bbox = unmap_box(meta, &t.bbox);
                }
                // Predictions and ground truth now share the original image
                // canvas. Keep the ordinary evaluator and sample writer.
                meta.ratio = [1., 1.];
                meta.pad = [0., 0.];
            });
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::Xyxy;

    #[test]
    fn asymmetric_padding_is_removed_after_reflection_and_indices_must_agree() {
        let view = ViewPair::new(32, 64).unwrap();
        let nms = NmsConfig::default();
        let make = |index, ratio, pad, bbox| Predicted {
            meta: vec![ImageMeta { index, orig_size: [3, 7], ratio, pad: [pad, 0.] }],
            dets: vec![vec![Detection { bbox, score: 0.8, class: 3 }]],
            truths: vec![vec![Truth { bbox, class: 3 }]],
        };
        let first = || make(8, [14. / 3., 32. / 7.], 9., Xyxy::new(9. + 14. / 3., 0., 9. + 28. / 3., 32.));
        // Scaled width 27 leaves 18 px on the left and 19 on the right.
        let mirror = |i| make(i, [9., 64. / 7.], 18., Xyxy::new(28., 0., 37., 64.));
        assert!(first().join(mirror(9), view, &nms).is_err());
        let out = first().join(mirror(8), view, &nms).unwrap();
        assert_eq!(out.dets[0].len(), 1);
        for b in [out.dets[0][0].bbox, out.truths[0][0].bbox] {
            for (x, y) in b.to_array().into_iter().zip([1., 0., 2., 7.]) {
                assert!((x - y).abs() < 1e-5);
            }
        }
    }
}
