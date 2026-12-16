//! Retain postprocessed detections of one batch while its other views arrive.
//! No dataset-wide prediction cache or unbounded device queue.

use folo_data::ImageMeta;
use rayon::prelude::*;

use super::unmap_box;
use crate::error::{Error, Result};
use crate::metrics::Truth;
use crate::nms::{Detection, NmsConfig};
use crate::tta::paired::{ViewPair, ViewSet};

pub(super) struct Predicted {
    pub(super) dets: Vec<Vec<Detection>>,
    pub(super) meta: Vec<ImageMeta>,
    pub(super) truths: Vec<Vec<Truth>>,
}

impl Predicted {
    fn unmap(&mut self, reflection: Option<ViewPair>) {
        self.dets.par_iter_mut().zip(&self.meta).for_each(|(dets, meta)| {
            for d in dets {
                if let Some(r) = reflection {
                    d.bbox = r.reflect_box(d.bbox);
                }
                d.bbox = unmap_box(meta, &d.bbox);
            }
        });
    }

    pub(super) fn join(mut self, rest: &mut [Self], views: ViewSet, nms: &NmsConfig) -> Result<Self> {
        let n = self.meta.len();
        if rest.len() + 1 != views.count()
            || self.dets.len() != n
            || self.truths.len() != n
            || rest.iter().any(|v| {
                v.dets.len() != n
                    || v.meta.len() != n
                    || self
                        .meta
                        .iter()
                        .zip(&v.meta)
                        .any(|(a, b)| a.index != b.index || a.orig_size != b.orig_size)
            })
        {
            return Err(Error::Dataset("validation views received different images".into()));
        }
        self.unmap(None);
        for (v, (_, reflection)) in rest.iter_mut().zip(views.iter().skip(1)) {
            v.unmap(reflection);
        }
        self.dets
            .par_iter_mut()
            .enumerate()
            .zip(self.meta.par_iter_mut())
            .zip(self.truths.par_iter_mut())
            .for_each(|(((i, dets), meta), truths)| {
                let others = rest.iter().map(|v| v.dets[i].as_slice());
                *dets = views.merge(dets, others, meta.orig_size, nms);
                for t in truths {
                    t.bbox = unmap_box(meta, &t.bbox);
                }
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
        let view = ViewSet::paired(32, 64).unwrap();
        let nms = NmsConfig::default();
        let make = |index, ratio, pad, bbox| Predicted {
            meta: vec![ImageMeta { index, orig_size: [3, 7], ratio, pad: [pad, 0.] }],
            dets: vec![vec![Detection { bbox, score: 0.8, class: 3 }]],
            truths: vec![vec![Truth { bbox, class: 3 }]],
        };
        let first = || make(8, [14. / 3., 32. / 7.], 9., Xyxy::new(9. + 14. / 3., 0., 9. + 28. / 3., 32.));
        // Scaled width 27 leaves 18 px on the left and 19 on the right.
        let mirror = |i| make(i, [9., 64. / 7.], 18., Xyxy::new(28., 0., 37., 64.));
        assert!(first().join(&mut [mirror(9)], view, &nms).is_err());
        let four = ViewSet::pyramid([32, 64, 32, 64]).unwrap();
        assert!(first().join(&mut [mirror(8), first(), mirror(9)], four, &nms).is_err());
        assert!(first().join(&mut [mirror(8)], four, &nms).is_err());
        let all = first().join(&mut [mirror(8), first(), mirror(8)], four, &nms).unwrap();
        assert_eq!(all.dets[0].len(), 1);
        assert_eq!(all.meta[0].pad, [0., 0.]);
        assert!((all.dets[0][0].score - 0.8).abs() < 1e-6);
        let out = first().join(&mut [mirror(8)], view, &nms).unwrap();
        assert_eq!(out.dets[0].len(), 1);
        for b in [out.dets[0][0].bbox, out.truths[0][0].bbox] {
            for (x, y) in b.to_array().into_iter().zip([1., 0., 2., 7.]) {
                assert!((x - y).abs() < 1e-5);
            }
        }
    }
}
