//! Retain postprocessed detections of one batch while its other views arrive.
//! No dataset-wide prediction cache or unbounded device queue.

use folo_data::{Batch, ImageMeta};
use rayon::prelude::*;

use super::unmap_box;
use crate::error::{Error, Result};
use crate::metrics::Truth;
use crate::nms::{Detection, NmsConfig};
use crate::tta::paired::{LIMIT, ViewPair, ViewSet, merge_hflip, reflect_box_h};

// Only the pixel tensor is compacted. The join needs every metadata row
// to check image identity and scatter the detections back to source order.
pub(super) fn select_pixels(batch: &mut Batch, keep: &[bool]) -> Result<()> {
    fn compact<T: Copy>(data: &mut Vec<T>, keep: &[bool]) -> Result<usize> {
        if keep.is_empty() || data.is_empty() || !data.len().is_multiple_of(keep.len()) {
            return Err(Error::Dataset("adaptive view missing host pixels".into()));
        }
        let stride = data.len() / keep.len();
        let mut dst = 0;
        for (src, &selected) in keep.iter().enumerate() {
            if selected {
                if dst != src {
                    data.copy_within(src * stride..(src + 1) * stride, dst * stride);
                }
                dst += 1;
            }
        }
        data.truncate(dst * stride);
        Ok(dst)
    }
    batch.shape[0] = if batch.images_u8.is_empty() {
        compact(&mut batch.images, keep)?
    } else {
        compact(&mut batch.images_u8, keep)?
    };
    Ok(())
}

pub(super) struct Predicted {
    pub(super) dets: Vec<Vec<Detection>>,
    pub(super) meta: Vec<ImageMeta>,
    pub(super) truths: Vec<Vec<Truth>>,
    pub(super) mirrored_width: Option<usize>,
}

impl Predicted {
    fn unmap(&mut self, reflection: Option<ViewPair>) {
        let width = self.mirrored_width.map(|w| w as f32).or_else(|| reflection.map(|r| r.mirrored as f32));
        self.dets.par_iter_mut().zip(&self.meta).for_each(|(dets, meta)| {
            for d in dets {
                if let Some(w) = width {
                    d.bbox = reflect_box_h(d.bbox, w);
                }
                d.bbox = unmap_box(meta, &d.bbox);
            }
        });
    }

    // Unmap only the candidates used for selection. The original
    // proposals and truth remain in canvas coordinates until join.
    pub(super) fn select(prefix: &[Self], views: ViewSet) -> Result<Vec<Option<usize>>> {
        debug_assert_eq!(Some(prefix.len()), views.decide_after());
        let n = prefix[0].meta.len();
        if prefix.iter().any(|p| p.dets.len() != n || p.meta.len() != n) {
            return Err(Error::Dataset("adaptive views have different lengths".into()));
        }
        Ok((0..n)
            .map(|i| {
                let candidates = prefix.iter().zip(views.iter()).flat_map(|(p, (_, reflection))| {
                    let width =
                        p.mirrored_width.map(|w| w as f32).or_else(|| reflection.map(|r| r.mirrored as f32));
                    p.dets[i].iter().take(LIMIT).map(move |d| {
                        let b = width.map_or(d.bbox, |w| reflect_box_h(d.bbox, w));
                        Detection { bbox: unmap_box(&p.meta[i], &b), ..*d }
                    })
                });
                views.select(candidates, prefix[0].meta[i].orig_size)
            })
            .collect())
    }

    /// Flip-symmetric adaptive slot selection over doubled prefix `[orig_0, flip_0, orig_1, flip_1, ...]`.
    pub(super) fn select_hflip(prefix: &[Self], views: ViewSet) -> Result<Vec<Option<usize>>> {
        let depth = views.decide_after().expect("adaptive views have decide_after");
        debug_assert_eq!(prefix.len(), depth * 2);
        let n = prefix[0].meta.len();
        if prefix.iter().any(|p| p.dets.len() != n || p.meta.len() != n) {
            return Err(Error::Dataset("adaptive views have different lengths".into()));
        }
        Ok((0..n)
            .map(|i| {
                let size = prefix[0].meta[i].orig_size;
                let pick_prefix = |flip_orient: bool| {
                    (0..depth).flat_map(move |slot| {
                        let p = &prefix[2 * slot + usize::from((slot % 2 == 1) ^ flip_orient)];
                        let width = p.mirrored_width.map(|w| w as f32);
                        p.dets[i].iter().take(LIMIT).map(move |d| {
                            let b = width.map_or(d.bbox, |w| reflect_box_h(d.bbox, w));
                            Detection { bbox: unmap_box(&p.meta[i], &b), ..*d }
                        })
                    })
                };
                views.select(pick_prefix(false), size).max(views.select(pick_prefix(true), size))
            })
            .collect())
    }

    /// Merge one unflipped batch and its horizontally reflected twin into original-image coordinates.
    pub(super) fn join_hflip_single(mut self, mut flipped: Self, nms: &NmsConfig) -> Result<Self> {
        let n = self.meta.len();
        if self.dets.len() != n
            || self.truths.len() != n
            || flipped.dets.len() != n
            || flipped.meta.len() != n
            || self
                .meta
                .iter()
                .zip(&flipped.meta)
                .any(|(a, b)| a.index != b.index || a.orig_size != b.orig_size)
        {
            return Err(Error::Dataset("validation views received different images".into()));
        }
        self.unmap(None);
        flipped.unmap(None);
        self.dets
            .par_iter_mut()
            .enumerate()
            .zip(self.meta.par_iter_mut())
            .zip(self.truths.par_iter_mut())
            .for_each(|(((i, dets), meta), truths)| {
                *dets = merge_hflip(dets, &flipped.dets[i], meta.orig_size, nms);
                for t in truths {
                    t.bbox = unmap_box(meta, &t.bbox);
                }
                meta.ratio = [1., 1.];
                meta.pad = [0., 0.];
            });
        Ok(self)
    }

    /// Merge `2 * views.count()` views (`[orig_0, flip_0, orig_1, flip_1, ...]`) by running the
    /// multi-view schedule in both mirror orientations and combining them symmetrically.
    pub(super) fn join_hflip_multi(
        mut all: Vec<Self>,
        views: ViewSet,
        nms: &NmsConfig,
        selected: &[Option<usize>],
    ) -> Result<Self> {
        let expected = views.count() * 2;
        if all.len() != expected {
            return Err(Error::Dataset("validation views received different images".into()));
        }
        let n = all[0].meta.len();
        let fixed = views.fixed_count();
        for slot in fixed..views.count() {
            let chosen = Some(slot);
            let want = selected.iter().filter(|&&s| s == chosen).count();
            for offset in 0..2 {
                let p = &mut all[2 * slot + offset];
                if selected.len() != n || p.dets.len() != want {
                    return Err(Error::Dataset("adaptive view output length mismatch".into()));
                }
                let mut compact = std::mem::take(&mut p.dets).into_iter();
                p.dets = selected
                    .iter()
                    .map(|&s| if s == chosen { compact.next().unwrap() } else { Vec::new() })
                    .collect();
            }
        }
        if all[0].dets.len() != n
            || all[0].truths.len() != n
            || all[1..].iter().any(|v| {
                v.dets.len() != n
                    || v.meta.len() != n
                    || all[0]
                        .meta
                        .iter()
                        .zip(&v.meta)
                        .any(|(a, b)| a.index != b.index || a.orig_size != b.orig_size)
            })
        {
            return Err(Error::Dataset("validation views received different images".into()));
        }
        for v in &mut all {
            v.unmap(None);
        }
        let view_nms = ViewPair::view_nms(nms);
        let mut meta = std::mem::take(&mut all[0].meta);
        let mut truths = std::mem::take(&mut all[0].truths);
        let dets: Vec<Vec<Detection>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let size = meta[i].orig_size;
                let pick = |slot: usize, flip_orient: bool| -> Option<&[Detection]> {
                    if slot >= fixed && selected[i] != Some(slot) {
                        return None;
                    }
                    let idx = 2 * slot + usize::from((slot % 2 == 1) ^ flip_orient);
                    Some(all[idx].dets[i].as_slice())
                };
                let dets_a =
                    views.merge(pick(0, false).expect("first view"), |k| pick(k, false), size, &view_nms);
                let dets_b =
                    views.merge(pick(0, true).expect("first view"), |k| pick(k, true), size, &view_nms);
                merge_hflip(&dets_a, &dets_b, size, nms)
            })
            .collect();
        meta.par_iter_mut().zip(truths.par_iter_mut()).for_each(|(m, ts)| {
            for t in ts {
                t.bbox = unmap_box(m, &t.bbox);
            }
            m.ratio = [1., 1.];
            m.pad = [0., 0.];
        });
        Ok(Predicted { dets, meta, truths, mirrored_width: None })
    }

    pub(super) fn join(
        mut self,
        rest: &mut [Self],
        views: ViewSet,
        nms: &NmsConfig,
        selected: &[Option<usize>],
    ) -> Result<Self> {
        let n = self.meta.len();
        let fixed = views.fixed_count();
        for (i, p) in rest.iter_mut().enumerate().skip(fixed - 1) {
            let chosen = Some(i + 1);
            if selected.len() != n || p.dets.len() != selected.iter().filter(|&&s| s == chosen).count() {
                return Err(Error::Dataset("adaptive view output length mismatch".into()));
            }
            // Metadata covers the full batch even for a compacted pass.
            let mut compact = std::mem::take(&mut p.dets).into_iter();
            p.dets = selected
                .iter()
                .map(|&s| if s == chosen { compact.next().unwrap() } else { Vec::new() })
                .collect();
        }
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
                let others = |slot: usize| {
                    (slot < fixed || selected[i] == Some(slot)).then(|| rest[slot - 1].dets[i].as_slice())
                };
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
            mirrored_width: None,
        };
        let first = || make(8, [14. / 3., 32. / 7.], 9., Xyxy::new(9. + 14. / 3., 0., 9. + 28. / 3., 32.));
        // Scaled width 27 leaves 18 px on the left and 19 on the right.
        let mirror = |i| make(i, [9., 64. / 7.], 18., Xyxy::new(28., 0., 37., 64.));
        assert!(first().join(&mut [mirror(9)], view, &nms, &[]).is_err());
        let four = ViewSet::pyramid([32, 64, 32, 64]).unwrap();
        assert!(first().join(&mut [mirror(8), first(), mirror(9)], four, &nms, &[]).is_err());
        assert!(first().join(&mut [mirror(8)], four, &nms, &[]).is_err());
        let all = first().join(&mut [mirror(8), first(), mirror(8)], four, &nms, &[]).unwrap();
        assert_eq!(all.dets[0].len(), 1);
        assert_eq!(all.meta[0].pad, [0., 0.]);
        assert!((all.dets[0][0].score - 0.8).abs() < 1e-6);
        let out = first().join(&mut [mirror(8)], view, &nms, &[]).unwrap();
        assert_eq!(out.dets[0].len(), 1);
        for b in [out.dets[0][0].bbox, out.truths[0][0].bbox] {
            for (x, y) in b.to_array().into_iter().zip([1., 0., 2., 7.]) {
                assert!((x - y).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn adaptive_selection_compacts_host_pixels_before_gpu_upload() {
        for bytes in [true, false] {
            let pixels: Vec<u8> = (0..30).collect();
            let mut batch = Batch {
                shape: [5, 3, 1, 2],
                images: if bytes { vec![] } else { pixels.iter().copied().map(f32::from).collect() },
                images_u8: if bytes { pixels } else { vec![] },
                meta: (0..5)
                    .map(|index| ImageMeta { index, orig_size: [2, 1], ratio: [1.; 2], pad: [0.; 2] })
                    .collect(),
                targets: vec![],
                target_weights: None,
                vfm_target: None,
                vfm_mask: None,
                vfm_shape: None,
                vfm_p4_target: None,
                vfm_p4_mask: None,
                vfm_p4_shape: None,
            };
            select_pixels(&mut batch, &[false, true, true, false, true]).unwrap();
            assert_eq!(batch.shape, [3, 3, 1, 2]);
            assert_eq!(batch.meta.iter().map(|m| m.index).collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
            let expected: Vec<u8> = (6..18).chain(24..30).collect();
            if bytes {
                assert_eq!(batch.images_u8, expected);
            } else {
                assert_eq!(batch.images, expected.into_iter().map(f32::from).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn adaptive_join_scatters_the_two_selected_rows_in_source_order() {
        let sides = [64, 96, 128, 160];
        let views = ViewSet::adaptive_pyramid(sides).unwrap();
        let nms = NmsConfig { conf: 0., ..NmsConfig::default() };
        let make = |k: usize| {
            let s = sides[k] as f32;
            let r = s / 640.;
            let meta = (0..3)
                .map(|index| ImageMeta { index, orig_size: [640, 320], ratio: [r, r], pad: [0., s * 0.25] })
                .collect();
            let dets = (0..3)
                .filter(|&i| k != 3 || i != 1)
                .map(|i| {
                    let len = if i == 1 { 160. } else { 12. };
                    let left = 40. + 160. * i as f32;
                    let x = if k % 2 == 1 { 640. - left - len } else { left };
                    let bbox = Xyxy::new(x * r, 200. * r, (x + len) * r, (200. + len) * r);
                    vec![Detection { bbox, score: 0.81, class: i as u32 }]
                })
                .collect();
            Predicted { meta, dets, truths: vec![Vec::new(); 3], mirrored_width: None }
        };
        let selected = Predicted::select(&[make(0), make(1)], views).unwrap();
        assert_eq!(selected, [Some(3), None, Some(3)]);
        let out = make(0).join(&mut [make(1), make(2), make(3)], views, &nms, &selected).unwrap();
        for (i, ds) in out.dets.iter().enumerate() {
            assert_eq!(ds.len(), 1);
            assert_eq!(ds[0].class, i as u32);
            assert!((ds[0].bbox.x1 - (40. + 160. * i as f32)).abs() < 2.);
            assert!(ds[0].score > 0.5);
        }
        let pair = ViewSet::adaptive_pair(sides).unwrap();
        let mut extra = [make(1), make(2), make(3)];
        let picks = [Some(2), Some(1), Some(2)];
        extra[0].dets = vec![extra[0].dets.remove(1)];
        extra[1].dets.remove(1);
        extra[2].dets.clear();
        let paired = make(0).join(&mut extra, pair, &nms, &picks).unwrap();
        for (i, ds) in paired.dets.iter().enumerate() {
            assert_eq!(ds.len(), 1);
            assert_eq!(ds[0].class, i as u32);
            assert!((ds[0].bbox.x1 - (40. + 160. * i as f32)).abs() < 2.);
        }
        for bad in [&[Some(3), None][..], &[Some(3); 3], &[None; 3]] {
            assert!(make(0).join(&mut [make(1), make(2), make(3)], views, &nms, bad).is_err());
        }
    }
}
