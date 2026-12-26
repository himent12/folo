//! Validation post-processing worker: GPU download, `Outputs::Pairs` candidate-list NMS with overflow
//! fallback, optional edge refinement, multi-view joining, and `Evaluator` / sample accumulation.

use std::sync::atomic::{AtomicUsize, Ordering};

use folo_core::{DType, Tensor};
use folo_data::Dataset;
use rayon::prelude::*;

use super::{ValConfig, ValSample, clipped_to_image, unmap_box};
use crate::boxes::Xyxy;
use crate::error::{Error, Result};
use crate::metrics::{Evaluator, Truth};
use crate::model::v2::{fuse_cls_iou_scores, fuse_one_cls_iou};
use crate::model::{DflAux, DflAuxOutputs, HeadMode, MultiLabelRows};
use crate::nms::{Detection, DflInputs, NmsConfig};
use crate::tta::paired::ViewSet;

use super::paired::Predicted;

pub(super) const MIN_PAIRS: usize = 16 * 1024;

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

pub(super) enum PairsOverflow {
    Decoded(Tensor),
    DeviceIou { decoded: Tensor, iou_raw: Tensor, iou_alpha: f32 },
}

fn host_f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    if t.dtype() == DType::F32 {
        Ok(t.to_vec::<f32>()?)
    } else {
        Ok(t.to_dtype(DType::F32)?.to_vec::<f32>()?)
    }
}

struct HostPairs {
    words: Vec<u32>,
    boxes: Vec<f32>,
    iou: Option<(Vec<f32>, f32)>,
    aux: DflAux,
}

/// Download `pairs`, per-image contiguous `boxes` slices (avoiding GPU gather copies for `B > 1` strided
/// `[B, 4, A]` slices of `[B, 4 + nc, A]`), optional `iou_raw`, and `aux` in one GPU submission.
fn download_pairs(
    pairs: &Tensor,
    boxes: &Tensor,
    overflow: &PairsOverflow,
    aux: DflAuxOutputs,
) -> Result<HostPairs> {
    let b = boxes.dims().first().copied().unwrap_or(0);
    let iou_ref = match overflow {
        PairsOverflow::Decoded(_) => None,
        PairsOverflow::DeviceIou { iou_raw, iou_alpha, .. } => Some((iou_raw, *iou_alpha)),
    };
    if b > 1 && !boxes.is_contiguous() {
        let box_views: Vec<Tensor> = (0..b).map(|i| Ok(boxes.narrow(0, i, 1)?)).collect::<Result<_>>()?;
        let mut primary: Vec<&Tensor> = Vec::with_capacity(1 + b + usize::from(iou_ref.is_some()));
        primary.push(pairs);
        primary.extend(box_views.iter());
        if let Some((iou_raw, _)) = iou_ref {
            primary.push(iou_raw);
        }
        let (host, aux) = download_with_aux(&primary, aux)?;
        let words = host[0].to_vec::<u32>()?;
        let mut boxes_host = Vec::with_capacity(boxes.numel());
        for t in &host[1..=b] {
            t.with_f32_slice(|s| boxes_host.extend_from_slice(s))?;
        }
        let iou = iou_ref.map(|(_, al)| Ok::<_, Error>((host_f32_vec(&host[1 + b])?, al))).transpose()?;
        return Ok(HostPairs { words, boxes: boxes_host, iou, aux });
    }
    let (host, aux) = match iou_ref {
        None => download_with_aux(&[pairs, boxes], aux)?,
        Some((iou_raw, _)) => download_with_aux(&[pairs, boxes, iou_raw], aux)?,
    };
    let words = host[0].to_vec::<u32>()?;
    let boxes_host = host[1].to_vec::<f32>()?;
    let iou = iou_ref.map(|(_, al)| Ok::<_, Error>((host_f32_vec(&host[2])?, al))).transpose()?;
    Ok(HostPairs { words, boxes: boxes_host, iou, aux })
}

pub(super) enum Outputs {
    MultiLabel(Vec<MultiLabelRows>),
    Host(Vec<(Vec<Xyxy>, Vec<f32>)>),
    HostIou { images: Vec<(Vec<Xyxy>, Vec<f32>)>, iou_vals: Vec<f32>, anchors: usize },
    Device(Tensor, usize),
    DeviceIou { decoded: Tensor, iou_raw: Tensor, anchors: usize },
    Pairs { pairs: Tensor, boxes: Tensor, overflow: PairsOverflow, cap: usize, anchors: usize },
}

pub(super) fn pairs_apply(nms: &NmsConfig) -> bool {
    nms.multi_label && nms.candidate_conf() >= f32::MIN_POSITIVE
}

pub(super) fn pair_capacity(most: usize, a: usize, nc: usize) -> Option<usize> {
    let half = (4 + nc).saturating_mul(a) / 2;
    let (want, limit) = (most + most / 4, half.saturating_sub(1) / 3);
    if want.saturating_mul(3) > half || limit == 0 {
        return None;
    }
    Some(want.max(MIN_PAIRS).next_multiple_of(1024).min(limit))
}

/// Download `primary` tensors alongside any device DFL stats in `aux` in one GPU round-trip when possible.
fn download_with_aux(primary: &[&Tensor], aux: DflAuxOutputs) -> Result<(Vec<Tensor>, DflAux)> {
    let dev = primary[0].device();
    if let Some(ctx) = folo_gpu::context_for(dev)
        && primary.iter().all(|t| t.device() == dev)
    {
        let stats_t = aux.device_stats_tensor().filter(|s| s.device() == dev);
        let mut dl: Vec<&Tensor> = primary.to_vec();
        if let Some(s) = stats_t {
            dl.push(s);
        }
        let mut host = folo_gpu::download_many(&ctx, &dl)?;
        let stats_raw = stats_t.map(|_| host.pop().expect("aux stats").to_vec::<f32>()).transpose()?;
        return Ok((host, aux.finish_with_stats(stats_raw)?));
    }
    let aux = aux.download()?;
    let host = primary
        .iter()
        .map(|t| {
            if t.device().is_cpu() {
                Ok((*t).clone())
            } else {
                Tensor::from_storage(folo_core::Storage::Cpu(t.to_cpu_storage()?), t.shape().clone())
            }
        })
        .collect::<folo_core::Result<_>>()?;
    Ok((host, aux))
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
                let (host, aux) = download_with_aux(&[&t], aux)?;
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
                let (host, aux) = download_with_aux(&[&decoded, &iou_raw], aux)?;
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
            Outputs::Pairs { pairs, boxes, overflow, cap, anchors: a } => {
                let hp = download_pairs(&pairs, &boxes, &overflow, aux)?;
                self.pairs_nms_host(
                    &hp.words,
                    &hp.boxes,
                    &overflow,
                    hp.iou.as_ref().map(|(v, al)| (v.as_slice(), *al)),
                    cap,
                    a,
                    nc,
                    &cfg.nms,
                    &hp.aux,
                )?
            }
        };
        if let Some(([width, height], mut pixels)) = edge_pixels {
            let stride = 3 * width * height;
            if pixels.len() != dets.len() * stride || meta.len() != dets.len() {
                return Err(Error::Dataset("edge pixels and detections disagree on batch size".into()));
            }
            if mirrored_width.is_some() {
                pixels.par_chunks_exact_mut(width).for_each(<[_]>::reverse);
                dets.par_iter_mut().zip(&meta).zip(pixels.par_chunks_exact(stride)).for_each(
                    |((ds, m), p)| {
                        let rw = (m.orig_size[0] as f32 * m.ratio[0]).round();
                        let mirrored_m =
                            folo_data::ImageMeta { pad: [width as f32 - rw - m.pad[0], m.pad[1]], ..*m };
                        crate::edges::refine_planar(
                            p,
                            width,
                            &mirrored_m,
                            ds,
                            cfg.edge_max_area_frac,
                            cfg.edge_table.as_deref(),
                        );
                    },
                );
            } else {
                dets.par_iter_mut().zip(&meta).zip(pixels.par_chunks_exact(stride)).for_each(
                    |((ds, m), p)| {
                        crate::edges::refine_planar(
                            p,
                            width,
                            m,
                            ds,
                            cfg.edge_max_area_frac,
                            cfg.edge_table.as_deref(),
                        );
                    },
                );
                if let Some(pool) = &self.edge_recycler {
                    pool.recycle_u8(pixels);
                }
            }
        }
        let mut current = Predicted { dets, meta, truths, mirrored_width };
        match self.merge {
            PostMerge::None => {}
            PostMerge::HflipSingle(nms) => {
                self.waiting.push(current);
                if self.waiting.len() < 2 {
                    return Ok(());
                }
                let flipped = self.waiting.pop().expect("mirrored pass");
                let orig = self.waiting.pop().expect("original pass");
                current = orig.join_hflip_single(flipped, nms)?;
            }
            PostMerge::Multi { views, nms, hflip: false } => {
                self.waiting.push(current);
                if self.waiting.len() < views.count() {
                    return Ok(());
                }
                let first = self.waiting.remove(0);
                current = first.join(&mut self.waiting, views, nms, &self.selected)?;
                self.waiting.clear();
            }
            PostMerge::Multi { views, nms, hflip: true } => {
                self.waiting.push(current);
                if self.waiting.len() < views.count() * 2 {
                    return Ok(());
                }
                let all = std::mem::take(&mut self.waiting);
                current = Predicted::join_hflip_multi(all, views, nms, &self.selected)?;
            }
        }
        let Predicted { dets, meta, truths, .. } = current;
        for (i, dets) in dets.into_iter().enumerate() {
            let meta = &meta[i];
            let clipped = clipped_to_image(&dets, meta);
            if cfg.eval.record_diagnostics {
                let id = ds
                    .image_path(meta.index)
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| format!("image_{}", meta.index));
                self.ev.add_image_with_id(id, &clipped, &truths[i]);
            } else {
                self.ev.add_image(&clipped, &truths[i]);
            }
            let unmap_dets = |min_score: Option<f32>| -> Vec<Detection> {
                dets.iter()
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
        Ok(())
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pairs_nms(
        &mut self,
        pairs: &Tensor,
        boxes: &Tensor,
        decoded: &Tensor,
        cap: usize,
        a: usize,
        nc: usize,
        nms: &NmsConfig,
        aux: &DflAux,
    ) -> Result<Vec<Vec<Detection>>> {
        self.pairs_nms_with_overflow(
            pairs,
            boxes,
            &PairsOverflow::Decoded(decoded.clone()),
            cap,
            a,
            nc,
            nms,
            aux,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pairs_nms_with_overflow(
        &mut self,
        pairs: &Tensor,
        boxes: &Tensor,
        overflow: &PairsOverflow,
        cap: usize,
        a: usize,
        nc: usize,
        nms: &NmsConfig,
        aux: &DflAux,
    ) -> Result<Vec<Vec<Detection>>> {
        let hp = download_pairs(pairs, boxes, overflow, DflAuxOutputs::Host(DflAux::default()))?;
        self.pairs_nms_host(
            &hp.words,
            &hp.boxes,
            overflow,
            hp.iou.as_ref().map(|(v, al)| (v.as_slice(), *al)),
            cap,
            a,
            nc,
            nms,
            aux,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pairs_nms_host(
        &mut self,
        words: &[u32],
        boxes: &[f32],
        overflow: &PairsOverflow,
        iou_host: Option<(&[f32], f32)>,
        cap: usize,
        a: usize,
        nc: usize,
        nms: &NmsConfig,
        aux: &DflAux,
    ) -> Result<Vec<Vec<Detection>>> {
        let region = folo_gpu::detect::candidate_region_words(cap);
        let b = words.len() / region;
        let counts: Vec<usize> = (0..b).map(|i| words[i * region] as usize).collect();
        self.most.fetch_max(counts.iter().copied().max().unwrap_or(0), Ordering::Relaxed);
        self.from_pairs += counts.iter().filter(|&&n| n <= cap).count();
        let mut overflow_idx = Vec::new();
        for (i, &n) in counts.iter().enumerate() {
            if n > a * nc {
                return Err(folo_nn::Error::Invalid(format!(
                    "candidates: {n} pairs for {a} anchors x {nc} classes"
                ))
                .into());
            }
            if n > cap {
                overflow_idx.push(i);
            }
        }
        let mut full: Vec<Option<Vec<f32>>> = vec![None; b];
        if !overflow_idx.is_empty() {
            let decoded = match overflow {
                PairsOverflow::Decoded(d) | PairsOverflow::DeviceIou { decoded: d, .. } => d,
            };
            let views: Vec<Tensor> = overflow_idx
                .iter()
                .map(|&i| Ok(decoded.narrow(0, i, 1)?.transpose(1, 2)?))
                .collect::<Result<_>>()?;
            let refs: Vec<&Tensor> = views.iter().collect();
            let (host_ov, _) = download_with_aux(&refs, DflAuxOutputs::Host(DflAux::default()))?;
            for (&i, t) in overflow_idx.iter().zip(host_ov) {
                full[i] = Some(t.to_vec::<f32>()?);
            }
        }
        let cand_conf = nms.candidate_conf();
        let want_iou_logits = nms.wants_iou_logits();
        (0..b)
            .into_par_iter()
            .map(|i| {
                let mut dfl: DflInputs<'_> = aux.inputs(i);
                if want_iou_logits && let Some((iou_vals, _)) = iou_host {
                    dfl.iou_logits = Some(&iou_vals[i * a..(i + 1) * a]);
                }
                if let Some(rows) = &full[i] {
                    return Ok(match iou_host {
                        Some((iou_vals, iou_alpha)) if iou_alpha > 0.0 => {
                            let mut imgs = crate::model::HeadOutput::split_decoded(rows, a, nc);
                            let (boxes, scores) = &mut imgs[0];
                            fuse_cls_iou_scores(scores, &iou_vals[i * a..(i + 1) * a], nc, iou_alpha);
                            crate::nms::postprocess_with_inputs(boxes, scores, dfl, nc, nms, HeadMode::O2m)
                        }
                        _ => crate::nms::non_max_suppression_rows_with_inputs(rows, dfl, nc, nms),
                    });
                }
                let n = counts[i];
                let recs = &words[i * region + 1..][..folo_gpu::detect::CANDIDATE_RECORD_WORDS * n];
                let mut list = Vec::with_capacity(n);
                let iou_img = iou_host
                    .filter(|&(_, al)| al > 0.0)
                    .map(|(vals, alpha)| (&vals[i * a..(i + 1) * a], alpha));
                for w in recs.as_chunks::<3>().0 {
                    if w[0] as usize >= a || w[1] as usize >= nc {
                        return Err(folo_nn::Error::Invalid(format!(
                            "candidates: pair ({}, {}) out of range",
                            w[0], w[1]
                        ))
                        .into());
                    }
                    let raw = f32::from_bits(w[2]);
                    match iou_img {
                        Some((iou_vals, alpha)) => {
                            let (fused, _) = fuse_one_cls_iou(raw, iou_vals[w[0] as usize], alpha);
                            if fused > cand_conf {
                                list.push((w[0], w[1], fused));
                            }
                        }
                        None => list.push((w[0], w[1], raw)),
                    }
                }
                let bx = &boxes[i * 4 * a..(i + 1) * 4 * a];
                let bbox = |j: u32| {
                    let j = j as usize;
                    Xyxy::new(bx[j], bx[a + j], bx[2 * a + j], bx[3 * a + j])
                };
                Ok(crate::nms::non_max_suppression_pairs_with_inputs(list, bbox, dfl, nms))
            })
            .collect()
    }
}
