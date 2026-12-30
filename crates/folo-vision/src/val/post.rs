//! Validation post-processing worker: GPU download, `Outputs::Pairs` candidate-list NMS with overflow
//! fallback, optional edge refinement, multi-view joining, and `Evaluator` / sample accumulation.

use std::sync::atomic::{AtomicUsize, Ordering};

use folo_core::Tensor;
use folo_data::Dataset;
use rayon::prelude::*;

use super::{ValConfig, ValSample, clip_to_image_in_place, unmap_box};
use crate::boxes::Xyxy;
use crate::error::{Error, Result};
use crate::metrics::{Evaluator, Truth};
use crate::model::pairs::{PairBatch, download_with_aux, host_f32_vec};
use crate::model::v2::fuse_cls_iou_scores;
use crate::model::{DflAux, DflAuxOutputs, HeadMode, MultiLabelRows};
use crate::nms::{Detection, NmsConfig};
use crate::tta::paired::ViewSet;

use super::paired::Predicted;

pub(super) struct Decoded {
    pub(super) images: Outputs,
    pub(super) edge_pixels: Option<([usize; 2], Vec<u8>)>,
    pub(super) aux: DflAuxOutputs,
    pub(super) nc: usize,
    pub(super) mode: HeadMode,
    pub(super) truths: Vec<Vec<Truth>>,
    pub(super) meta: Vec<folo_data::ImageMeta>,
    pub(super) mirrored_width: Option<usize>,
}

#[derive(Clone, Copy)]
pub(super) enum PostMerge<'a> {
    None,
    HflipSingle(&'a NmsConfig),
    Multi { views: ViewSet, nms: &'a NmsConfig, hflip: bool },
}

pub(super) enum Outputs {
    MultiLabel(Vec<MultiLabelRows>),
    Host(Vec<(Vec<Xyxy>, Vec<f32>)>),
    HostIou { images: Vec<(Vec<Xyxy>, Vec<f32>)>, iou_vals: Vec<f32>, anchors: usize },
    Device(Tensor, usize),
    DeviceIou { decoded: Tensor, iou_raw: Tensor, anchors: usize },
    Pairs(PairBatch),
}

pub(super) struct Post<'a> {
    pub(super) ev: Evaluator,
    pub(super) edge_recycler: Option<folo_data::BatchRecycler>,
    pub(super) samples: Vec<ValSample>,
    pub(super) kept: Vec<(usize, Vec<Detection>)>,
    index: usize,
    most: &'a AtomicUsize,
    pub(super) from_pairs: usize,
    pub(super) merge: PostMerge<'a>,
    pub(super) waiting: Vec<Predicted>,
    pub(super) selected: Vec<Option<usize>>,
    pub(super) used: [usize; 3],
}

impl<'a> Post<'a> {
    pub(super) fn new(ev: Evaluator, most: &'a AtomicUsize) -> Self {
        Post {
            ev,
            edge_recycler: None,
            samples: Vec::new(),
            kept: Vec::new(),
            index: 0,
            most,
            from_pairs: 0,
            merge: PostMerge::None,
            waiting: Vec::new(),
            selected: Vec::new(),
            used: [0; 3],
        }
    }

    pub(super) fn add(&mut self, d: Decoded, ds: &dyn Dataset, cfg: &ValConfig) -> Result<()> {
        let Decoded { images, edge_pixels, aux, nc, mode, truths, meta, mirrored_width } = d;
        let run_images_iou = |imgs: Vec<(Vec<Xyxy>, Vec<f32>)>,
                              aux: &DflAux,
                              iou_vals: Option<(&[f32], usize)>|
         -> Vec<Vec<Detection>> {
            imgs.into_par_iter()
                .enumerate()
                .map(|(i, (b, s))| {
                    let mut dfl = aux.inputs(i);
                    dfl.iou_logits = iou_vals.map(|(v, a)| &v[i * a..(i + 1) * a]);
                    crate::nms::postprocess_with_inputs(&b, &s, dfl, nc, &cfg.nms, mode)
                })
                .collect()
        };
        let mut dets: Vec<Vec<Detection>> = match images {
            Outputs::MultiLabel(rows) => rows.into_par_iter().map(|r| r.finish(nc, &cfg.nms)).collect(),
            Outputs::Host(images) => run_images_iou(images, &aux.download()?, None),
            Outputs::HostIou { images, iou_vals, anchors: a } => {
                let iou_arg = cfg.nms.wants_iou_logits().then_some((iou_vals.as_slice(), a));
                run_images_iou(images, &aux.download()?, iou_arg)
            }
            Outputs::Device(t, a) => {
                let (host, aux) = download_with_aux::<Error>(&[&t], aux)?;
                host[0].with_f32_slice(|all| {
                    if mode == HeadMode::O2m {
                        all.par_chunks_exact(a * (4 + nc))
                            .enumerate()
                            .map(|(i, rows)| {
                                crate::nms::non_max_suppression_rows_with_inputs(
                                    rows,
                                    aux.inputs(i),
                                    nc,
                                    &cfg.nms,
                                )
                            })
                            .collect()
                    } else {
                        run_images_iou(crate::model::HeadOutput::split_decoded(all, a, nc), &aux, None)
                    }
                })?
            }
            Outputs::DeviceIou { decoded, iou_raw, anchors: a } => {
                let (host, aux) = download_with_aux::<Error>(&[&decoded, &iou_raw], aux)?;
                let iou_vals = host_f32_vec(&host[1])?;
                let iou_arg = cfg.nms.wants_iou_logits().then_some((iou_vals.as_slice(), a));
                host[0].with_f32_slice(|all| {
                    let mut images = crate::model::HeadOutput::split_decoded(all, a, nc);
                    if cfg.iou_alpha > 0.0 {
                        images.par_iter_mut().zip(iou_vals.par_chunks_exact(a)).for_each(
                            |((_, scores), iou_img)| {
                                fuse_cls_iou_scores(scores, iou_img, nc, cfg.iou_alpha);
                            },
                        );
                    }
                    run_images_iou(images, &aux, iou_arg)
                })?
            }
            Outputs::Pairs(pairs) => self.pairs_nms(&pairs, &cfg.nms, aux)?,
        };
        if let Some(([width, height], mut pixels)) = edge_pixels {
            let stride = 3 * width * height;
            if pixels.len() != dets.len() * stride || meta.len() != dets.len() {
                return Err(Error::Dataset("edge pixels and detections disagree on batch size".into()));
            }
            let mirrored = mirrored_width.is_some();
            if mirrored {
                pixels.par_chunks_exact_mut(width).for_each(<[_]>::reverse);
            }
            dets.par_iter_mut().zip(&meta).zip(pixels.par_chunks_exact(stride)).for_each(|((ds, m), p)| {
                let eff = if mirrored {
                    let rw = (m.orig_size[0] as f32 * m.ratio[0]).round();
                    folo_data::ImageMeta { pad: [width as f32 - rw - m.pad[0], m.pad[1]], ..*m }
                } else {
                    *m
                };
                crate::edges::refine_planar(
                    p,
                    width,
                    &eff,
                    ds,
                    cfg.edge_max_area_frac,
                    cfg.edge_table.as_deref(),
                );
            });
            if !mirrored && let Some(pool) = &self.edge_recycler {
                pool.recycle_u8(pixels);
            }
        }
        let mut current = Predicted { dets, meta, truths, mirrored_width };
        if !matches!(self.merge, PostMerge::None) {
            self.waiting.push(current);
            let need = match self.merge {
                PostMerge::None => unreachable!(),
                PostMerge::HflipSingle(_) => 2,
                PostMerge::Multi { views, hflip, .. } => views.count() * if hflip { 2 } else { 1 },
            };
            if self.waiting.len() < need {
                return Ok(());
            }
            let mut all = std::mem::take(&mut self.waiting);
            current = match self.merge {
                PostMerge::None => unreachable!(),
                PostMerge::HflipSingle(nms) => {
                    let flipped = all.pop().expect("mirrored pass");
                    all.pop().expect("original pass").join_hflip_single(flipped, nms)?
                }
                PostMerge::Multi { views, nms, hflip: false } => {
                    all.remove(0).join(&mut all, views, nms, &self.selected)?
                }
                PostMerge::Multi { views, nms, hflip: true } => {
                    Predicted::join_hflip_multi(all, views, nms, &self.selected)?
                }
            };
        }
        let Predicted { mut dets, meta, truths, .. } = current;
        if dets.len() != meta.len() || dets.len() != truths.len() {
            return Err(Error::Dataset(format!(
                "validation batch size mismatch: {} detection lists, {} image metas, {} truth lists",
                dets.len(),
                meta.len(),
                truths.len()
            )));
        }
        if self.index < cfg.samples || cfg.keep_detections {
            for (i, dets_i) in dets.iter().enumerate() {
                let meta = &meta[i];
                let unmap_dets = |min_score: Option<f32>| -> Vec<Detection> {
                    dets_i
                        .iter()
                        .filter(|d| min_score.is_none_or(|c| d.score >= c))
                        .map(|d| Detection { bbox: unmap_box(meta, &d.bbox), ..*d })
                        .collect()
                };
                if self.index < cfg.samples {
                    self.samples.push(ValSample {
                        index: meta.index,
                        file: ds.image_path(meta.index).map(|p| p.display().to_string()),
                        width: meta.orig_size[0],
                        height: meta.orig_size[1],
                        truth: truths[i]
                            .iter()
                            .map(|t| Truth { bbox: unmap_box(meta, &t.bbox), class: t.class })
                            .collect(),
                        pred: unmap_dets(Some(cfg.sample_conf)),
                    });
                }
                if cfg.keep_detections {
                    self.kept.push((meta.index, unmap_dets(None)));
                }
                self.index += 1;
            }
        } else {
            self.index += dets.len();
        }
        for (dets_i, m) in dets.iter_mut().zip(&meta) {
            clip_to_image_in_place(dets_i, m);
        }
        let diag_ids: Vec<String> = if cfg.eval.record_diagnostics {
            meta.iter()
                .map(|m| {
                    ds.image_path(m.index)
                        .map_or_else(|| format!("image_{}", m.index), |p| p.display().to_string())
                })
                .collect()
        } else {
            Vec::new()
        };
        let batch: Vec<(Option<&str>, &[Detection], &[Truth])> = dets
            .iter()
            .zip(&truths)
            .enumerate()
            .map(|(i, (d, t))| (diag_ids.get(i).map(String::as_str), d.as_slice(), t.as_slice()))
            .collect();
        self.ev.add_batch_par(&batch);
        Ok(())
    }

    pub(super) fn pairs_nms(
        &mut self,
        pairs: &PairBatch,
        nms: &NmsConfig,
        aux: DflAuxOutputs,
    ) -> Result<Vec<Vec<Detection>>> {
        pairs.finish(nms, aux, |counts, cap| {
            self.most.fetch_max(counts.iter().copied().max().unwrap_or(0), Ordering::Relaxed);
            self.from_pairs += counts.iter().filter(|&&n| n <= cap).count();
        })
    }
}
