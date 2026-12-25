//! The frozen teacher of a distillation run (`TrainConfig.distill`, docs/MODEL.md §8.9).

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::Module;
use folo_nn::io::ModelFile;

use crate::error::{Error, Result};
use crate::loss::DistillAssignment;
use crate::loss::distill::{
    DistillConfig, DistillLoss, DistillTargets, TeacherView, cross_kd_loss_fused_device,
    cross_kd_loss_fused_with_context, cross_kd_loss_with_context, distill_loss_fused_device,
    distill_loss_fused_with_context, distill_loss_with_context, fused_supported, gt_verify_weights_cpu,
    iou_distill_loss, iou_distill_loss_with_inv_normaliser,
};
use crate::model::v2::CrossKdFeatures;
use crate::model::{Detector, HeadMode};

/// Resolve a single teacher entry to a `.folo` file or cached published weights.
pub fn resolve_teacher(teacher: &str) -> Result<PathBuf> {
    resolve_teacher_in(teacher, &folo_api::weights::cache_dir())
}

/// Resolve `distill.teacher` to one or more `.folo` paths.
///
/// If the raw string names an existing file, it is treated as a single teacher path (even if its
/// filename contains a comma). Otherwise a comma-separated list (`path1.folo,path2.folo` or
/// published names) resolves each entry in order for multi-teacher ensembling (equal-weight by
/// default, or weighted via `distill.teacher_weights`).
pub fn resolve_teachers(teacher: &str) -> Result<Vec<PathBuf>> {
    resolve_teachers_in(teacher, &folo_api::weights::cache_dir())
}

fn resolve_teachers_in(teacher: &str, cache: &Path) -> Result<Vec<PathBuf>> {
    if Path::new(teacher).is_file() {
        return Ok(vec![PathBuf::from(teacher)]);
    }
    if teacher.contains(',') {
        let mut paths = Vec::new();
        for part in teacher.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                return Err(Error::Config(format!(
                    "distill.teacher `{teacher}` contains an empty entry in its comma-separated teacher list"
                )));
            }
            paths.push(resolve_teacher_in(trimmed, cache)?);
        }
        return Ok(paths);
    }
    Ok(vec![resolve_teacher_in(teacher, cache)?])
}

fn resolve_teacher_in(teacher: &str, cache: &Path) -> Result<PathBuf> {
    let p = Path::new(teacher);
    if p.is_file() {
        return Ok(p.to_path_buf());
    }
    if let Some(w) = folo_api::weights::find(teacher) {
        let path = cache.join(w.asset);
        if path.is_file() {
            return Ok(path);
        }
        return Err(Error::Config(format!(
            "the teacher `{teacher}` (distill.teacher) is not downloaded ({} does not exist); run `folo weights pull {teacher}`",
            folo_api::json::path(&path)
        )));
    }
    // Old checkpoints record the original teacher name. Never substitute a newer model
    // during resume, or treat an arbitrary path as relative to the weights cache.
    if matches!(
        teacher.strip_suffix("-f16").unwrap_or(teacher),
        "folo-s-coco"
            | "folo2-s-plus-coco"
            | "folo-n-coco"
            | "folo-n-coco-v2"
            | "folo-n-coco-v3"
            | "folo-n-coco-v4"
            | "folo-n-coco-v5"
            | "folo-n-coco-v6"
    ) {
        let path = cache.join(format!("{teacher}.folo"));
        if path.is_file() {
            return Ok(path);
        }
        return Err(Error::Config(format!(
            "the retired teacher `{teacher}` (distill.teacher) is missing from {}. Restore the original file there or pass its path with --teacher",
            folo_api::json::path(&path)
        )));
    }
    Err(Error::Config(format!(
        "the teacher {} (distill.teacher) does not exist; pass a .folo weights file or a published name ({})",
        folo_api::json::path(p),
        folo_api::weights::names()
    )))
}

fn refuse_own_checkpoint(teacher: &Path, run_dir: &Path) -> Result<()> {
    let Ok(t) = teacher.canonicalize() else { return Ok(()) };
    for name in ["last.folo", "best.folo"] {
        if run_dir.join("weights").join(name).canonicalize().is_ok_and(|c| c == t) {
            return Err(Error::Config(format!(
                "the teacher {} (distill.teacher) is this run's own checkpoint, which training overwrites; copy it first and pass the copy",
                folo_api::json::path(teacher)
            )));
        }
    }
    Ok(())
}

/// Raw head logits returned by [`Teacher::cross_forward`] when running a frozen FOLO v2 teacher's
/// head tail on a student's [`CrossKdFeatures`].
#[derive(Clone, Debug)]
pub struct TeacherOutput {
    /// `[B, 4 · reg_max, A]` cross-head DFL box logits (connected to student `box_feats`).
    pub box_raw: Tensor,
    /// `[B, nc, A]` cross-head class logits (connected to student `cls_feats`).
    pub cls_raw: Tensor,
}

pub(super) struct Teacher {
    models: Vec<Detector>,
    weights: Vec<f32>,
    iou_weights: Vec<Option<f32>>,
    iou_teachers: usize,
    dtype: DType,
    cfg: DistillConfig,
}

/// Maximum cached GPU forward plans kept by a frozen teacher during multi-scale training so varying
/// `(H, W)` resolutions never pin unbounded activation memory in VRAM.
pub(crate) const MAX_MULTISCALE_TEACHER_PLANS: usize = 8;

impl Teacher {
    pub(super) fn load(
        cfg: &DistillConfig,
        student: &Detector,
        device: Device,
        amp: bool,
        multi_scale: bool,
        run_dir: Option<&Path>,
    ) -> Result<(Self, Vec<(folo_api::LogLevel, String)>)> {
        let paths = resolve_teachers(&cfg.teacher)?;
        let weights = cfg.normalized_teacher_weights(paths.len())?;
        let per_teacher_plan_limit = (MAX_MULTISCALE_TEACHER_PLANS / paths.len()).max(1);
        let dtype = if amp && !device.is_cpu() { DType::F16 } else { DType::F32 };
        let mut models = Vec::with_capacity(paths.len());
        let mut showns = Vec::with_capacity(paths.len());
        let mut class_warnings = Vec::new();
        for path in &paths {
            if let Some(dir) = run_dir {
                refuse_own_checkpoint(path, dir)?;
            }
            let shown = folo_api::json::path(path);
            let file = ModelFile::open(path)?;
            let model = Detector::from_file_for_inference(&file, device, dtype)?;
            for (what, t, s) in [
                ("nc", model.num_classes().to_string(), student.num_classes().to_string()),
                ("reg_max", model.reg_max().to_string(), student.reg_max().to_string()),
                ("dfl_margin", model.dfl_margin().to_string(), student.dfl_margin().to_string()),
                ("strides", format!("{:?}", model.strides()), format!("{:?}", student.strides())),
            ] {
                if t != s {
                    return Err(Error::Config(format!(
                        "the teacher {shown} has {what} {t}, the student {s}: distillation needs a teacher with the student's number of classes, reg_max, dfl_margin and strides (distill.teacher)"
                    )));
                }
            }
            model.set_forward_plans(true);
            if multi_scale {
                model.set_forward_plan_limit(Some(per_teacher_plan_limit));
            }
            if model.classes() != student.classes() {
                class_warnings.push((
                    folo_api::LogLevel::Warn,
                    format!(
                        "the teacher {shown}'s class names differ from the dataset's (teacher {:?}, dataset {:?}); classes are matched by index",
                        model.classes(),
                        student.classes()
                    ),
                ));
            }
            models.push(model);
            showns.push(shown);
        }
        let primary = &models[0];
        let mut cross_adapted = false;
        if cfg.cross_kd_gain > 0.0 {
            match (primary.as_v2(), student.as_v2()) {
                (Some(tv2), Some(sv2)) => {
                    cross_adapted = tv2.head.c_box != sv2.head.c_box || tv2.head.c_cls != sv2.head.c_cls;
                }
                _ => {
                    return Err(Error::Config(format!(
                        "distill.cross_kd_gain ({}) requires a FOLO v2 teacher and student (teacher {}, student {})",
                        cfg.cross_kd_gain,
                        primary.arch(),
                        student.arch()
                    )));
                }
            }
        }
        let iou_teachers = models.iter().filter(|m| m.has_iou_head()).count();
        if cfg.iou_gain > 0.0 {
            if !student.has_iou_head() {
                return Err(Error::Config(format!(
                    "distill.iou_gain ({}) requires a FOLO v2 student with iou_head enabled (student {}, set v2_iou_head=true)",
                    cfg.iou_gain,
                    student.arch()
                )));
            }
            if iou_teachers == 0 {
                return Err(Error::Config(format!(
                    "distill.iou_gain ({}) requires at least one FOLO v2 teacher with iou_head enabled (distill.teacher `{}` has none)",
                    cfg.iou_gain, cfg.teacher
                )));
            }
        }
        let iou_weights = if cfg.iou_gain > 0.0
            && let Some(raw_ws) = &cfg.teacher_weights
        {
            let iou_sum: f64 = models
                .iter()
                .zip(raw_ws)
                .filter_map(|(m, &w)| m.has_iou_head().then_some(f64::from(w)))
                .sum();
            models
                .iter()
                .zip(raw_ws)
                .enumerate()
                .map(|(i, (m, &w))| {
                    if !m.has_iou_head() {
                        return Ok(None);
                    }
                    let norm = (f64::from(w) / iou_sum) as f32;
                    if !(norm.is_normal() && norm > 0.0) {
                        return Err(Error::Config(format!(
                            "distill.teacher_weights[{i}] ({w}) underflows after IoU-subset normalization (sum {iou_sum})"
                        )));
                    }
                    Ok(Some(norm))
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![None; models.len()]
        };
        let cwd_note = if cfg.cwd_gain > 0.0 {
            format!(", cwd_gain {} (T={})", cfg.cwd_gain, cfg.cwd_temperature)
        } else {
            String::new()
        };
        let cross_note = if cfg.cross_kd_gain > 0.0 {
            if cross_adapted {
                format!(", cross_kd_gain {} (1x1 adapted)", cfg.cross_kd_gain)
            } else {
                format!(", cross_kd_gain {}", cfg.cross_kd_gain)
            }
        } else {
            String::new()
        };
        let iou_note = if cfg.iou_gain > 0.0 {
            if models.len() > 1 {
                format!(", iou_gain {} ({iou_teachers}/{} teachers)", cfg.iou_gain, models.len())
            } else {
                format!(", iou_gain {}", cfg.iou_gain)
            }
        } else {
            String::new()
        };
        let summary = if models.len() == 1 {
            format!(
                "distilling from {} ({}, {} parameters, {dtype}): cls_gain {}, dfl_gain {}, temperature {}{cwd_note}{cross_note}{iou_note}",
                showns[0],
                primary.arch(),
                primary.num_parameters(),
                cfg.cls_gain,
                cfg.dfl_gain,
                cfg.temperature
            )
        } else {
            let total_params: usize = models.iter().map(Module::num_parameters).sum();
            let desc: Vec<String> = showns
                .iter()
                .zip(&models)
                .zip(&weights)
                .map(|((s, m), w)| {
                    if cfg.teacher_weights.is_some() {
                        format!("{s} ({}, w={w:.3})", m.arch())
                    } else {
                        format!("{s} ({})", m.arch())
                    }
                })
                .collect();
            format!(
                "distilling from {}-teacher ensemble [{}] ({total_params} total parameters, {dtype}): cls_gain {}, dfl_gain {}, temperature {}{cwd_note}{cross_note}{iou_note}",
                models.len(),
                desc.join(", "),
                cfg.cls_gain,
                cfg.dfl_gain,
                cfg.temperature
            )
        };
        let mut logs = vec![(folo_api::LogLevel::Info, summary)];
        if models.len() > 1 && (cfg.cwd_gain > 0.0 || cfg.cross_kd_gain > 0.0) {
            let mut feats = Vec::new();
            if cfg.cwd_gain > 0.0 {
                feats.push("CWD");
            }
            if cfg.cross_kd_gain > 0.0 {
                feats.push("CrossKD");
            }
            logs.push((
                folo_api::LogLevel::Info,
                format!(
                    "multi-teacher ensemble ({} teachers): {} target primary teacher 0 ({}, {})",
                    models.len(),
                    feats.join(" + "),
                    showns[0],
                    primary.arch()
                ),
            ));
        }
        logs.extend(class_warnings);
        Ok((Self { models, weights, iou_weights, iou_teachers, dtype, cfg: cfg.clone() }, logs))
    }

    /// Number of frozen teacher models in this teacher or ensemble (`>= 1`).
    #[cfg(test)]
    pub fn num_teachers(&self) -> usize {
        self.models.len()
    }

    /// Normalized per-teacher ensemble weights summing to `1.0`.
    #[cfg(test)]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Pre-normalized per-teacher IoU-head subset weights (`None` for teachers without `iou_head`).
    #[cfg(test)]
    pub fn iou_weights(&self) -> &[Option<f32>] {
        &self.iou_weights
    }

    /// Neck channel widths `[C_P3, C_P4, C_P5]` of primary teacher 0 (used for CWD adapters).
    pub(super) fn primary_neck_channels(&self) -> [usize; 3] {
        self.models[0].neck_channels()
    }

    /// `(c_box, c_cls)` head widths of primary teacher 0 when it is a FOLO v2 model.
    pub(super) fn primary_v2_head_widths(&self) -> Option<(usize, usize)> {
        self.models[0].as_v2().map(|v2| (v2.head.c_box, v2.head.c_cls))
    }

    pub(super) fn batch(&self, x: &Tensor) -> Result<TeacherBatch> {
        let _g = no_grad();
        let x_t = x.to_dtype(self.dtype)?;
        let want_pyramid = self.cfg.cwd_gain > 0.0;
        let want_iou = self.cfg.iou_gain > 0.0;
        let (box_raw, cls_raw, reg_max, pyramid, iou_prob) = if self.models.len() == 1 {
            let (det, pyr) = if want_pyramid {
                let (d, p) = self.models[0].forward_head_with_pyramid(&x_t, HeadMode::O2m)?;
                (d, Some(p))
            } else {
                (self.models[0].forward_head(&x_t, HeadMode::O2m)?, None)
            };
            let iou_p = if want_iou {
                det.iou_raw.map(|ir| ir.to_dtype(DType::F32)?.sigmoid()).transpose()?
            } else {
                None
            };
            (det.head.box_raw, det.head.cls_raw, det.head.reg_max, pyr, iou_p)
        } else {
            let weighted = self.cfg.teacher_weights.is_some();
            let (det0, pyr0) = if want_pyramid {
                let (d, p) = self.models[0].forward_head_with_pyramid(&x_t, HeadMode::O2m)?;
                (d, Some(p))
            } else {
                (self.models[0].forward_head(&x_t, HeadMode::O2m)?, None)
            };
            let reg_max = det0.head.reg_max;
            let (mut box_sum, mut cls_sum) = if weighted {
                let w0 = self.weights[0];
                (
                    det0.head.box_raw.to_dtype(DType::F32)?.mul_scalar(w0)?,
                    det0.head.cls_raw.to_dtype(DType::F32)?.mul_scalar(w0)?,
                )
            } else {
                (det0.head.box_raw.to_dtype(DType::F32)?, det0.head.cls_raw.to_dtype(DType::F32)?)
            };
            let mut iou_sum: Option<Tensor> = None;
            let mut iou_count = 0usize;
            let mut push_iou = |idx: usize, ir: Tensor| -> Result<()> {
                let p = ir.to_dtype(DType::F32)?.sigmoid()?;
                let term = if weighted && self.iou_teachers > 1 {
                    let wi = self.iou_weights[idx].ok_or_else(|| {
                        Error::Config(format!("internal: missing IoU subset weight for teacher {idx}"))
                    })?;
                    p.mul_scalar(wi)?
                } else {
                    p
                };
                iou_sum = Some(match iou_sum.take() {
                    Some(acc) => acc.add(&term)?,
                    None => term,
                });
                iou_count += 1;
                Ok(())
            };
            if want_iou && let Some(ir) = det0.iou_raw {
                push_iou(0, ir)?;
            }
            for (idx, (m, &wk)) in self.models[1..].iter().zip(&self.weights[1..]).enumerate() {
                let det = m.forward_head(&x_t, HeadMode::O2m)?;
                let b = det.head.box_raw.to_dtype(DType::F32)?;
                let c = det.head.cls_raw.to_dtype(DType::F32)?;
                if weighted {
                    box_sum = box_sum.add(&b.mul_scalar(wk)?)?;
                    cls_sum = cls_sum.add(&c.mul_scalar(wk)?)?;
                } else {
                    box_sum = box_sum.add(&b)?;
                    cls_sum = cls_sum.add(&c)?;
                }
                if want_iou && let Some(ir) = det.iou_raw {
                    push_iou(idx + 1, ir)?;
                }
            }
            let (box_raw, cls_raw) = if weighted {
                (box_sum, cls_sum)
            } else {
                let inv_n = 1.0 / self.models.len() as f32;
                (box_sum.mul_scalar(inv_n)?, cls_sum.mul_scalar(inv_n)?)
            };
            let iou_p = match iou_sum {
                Some(sum) if !weighted && iou_count > 1 => Some(sum.div_scalar(iou_count as f32)?),
                other => other,
            };
            (box_raw, cls_raw, reg_max, pyr0, iou_p)
        };
        let (kind, iou_weights) = if fused_supported(&cls_raw, reg_max) {
            let w = if iou_prob.is_some() {
                let (b, _, a) = cls_raw.dims3()?;
                Some(cls_raw.to_dtype(DType::F32)?.max(1, false)?.reshape([b, 1, a])?.sigmoid()?)
            } else {
                None
            };
            (TeacherBatchKind::Raw { box_raw, cls_raw, reg_max }, w)
        } else {
            let view = TeacherView::new(&box_raw, &cls_raw, reg_max, self.cfg.temperature)?;
            let raw_box = self.cfg.gt_verify.then_some(box_raw);
            let targets = DistillTargets::new(&view)?;
            let w = if iou_prob.is_some() {
                let (b, _, a) = targets.cls_prob.dims3()?;
                Some(targets.cls_prob.max(1, false)?.reshape([b, 1, a])?)
            } else {
                None
            };
            (TeacherBatchKind::Targets { targets, raw_box, reg_max }, w)
        };
        let iou = iou_prob.zip(iou_weights);
        Ok(TeacherBatch { kind, pyramid, iou })
    }

    /// True when primary teacher 0 is a FOLO v2 model whose `LazyAlignHead` matches the student's
    /// `(c_box, c_cls)` widths for zero-adapter Box + Cls CrossKD (`docs/MODEL.md` §11.1).
    #[cfg(test)]
    pub fn supports_cross_kd(&self, student_c_box: usize, student_c_cls: usize) -> bool {
        self.models[0]
            .as_v2()
            .is_some_and(|v2| v2.head.c_box == student_c_box && v2.head.c_cls == student_c_cls)
    }

    /// Run primary frozen teacher 0's `o2m` head tail (`box.conv1 -> box.out`, `cls.conv0 -> cls.out`)
    /// on the student's (optionally adapted) [`CrossKdFeatures`]. Teacher weights remain strictly
    /// detached while autograd gradients flow cleanly back into `feats`.
    pub fn cross_forward(&self, feats: &CrossKdFeatures) -> Result<TeacherOutput> {
        let Some(v2) = self.models[0].as_v2() else {
            return Err(Error::Config(format!(
                "CrossKD requires a FOLO v2 teacher, got {}",
                self.models[0].arch()
            )));
        };
        let cast = CrossKdFeatures {
            box_feats: [
                feats.box_feats[0].to_dtype(self.dtype)?,
                feats.box_feats[1].to_dtype(self.dtype)?,
                feats.box_feats[2].to_dtype(self.dtype)?,
            ],
            cls_feats: [
                feats.cls_feats[0].to_dtype(self.dtype)?,
                feats.cls_feats[1].to_dtype(self.dtype)?,
                feats.cls_feats[2].to_dtype(self.dtype)?,
            ],
        };
        let (box_raw, cls_raw) = v2.head.forward_cross_tail(&cast)?;
        Ok(TeacherOutput { box_raw, cls_raw })
    }
}

pub(super) struct TeacherBatch {
    kind: TeacherBatchKind,
    pyramid: Option<[Tensor; 3]>,
    iou: Option<(Tensor, Tensor)>,
}

enum TeacherBatchKind {
    Raw { box_raw: Tensor, cls_raw: Tensor, reg_max: usize },
    Targets { targets: DistillTargets, raw_box: Option<Tensor>, reg_max: usize },
}

impl TeacherBatch {
    pub(super) fn is_host_targets(&self) -> bool {
        matches!(self.kind, TeacherBatchKind::Targets { .. })
    }

    pub(super) fn pyramid(&self) -> Option<&[Tensor; 3]> {
        self.pyramid.as_ref()
    }

    pub(super) fn iou_loss(
        &self,
        student_iou_raw: &Tensor,
        tss: f32,
        cfg: &DistillConfig,
    ) -> Result<Option<Tensor>> {
        let Some((iou_prob, anchor_w)) = &self.iou else {
            return Ok(None);
        };
        if cfg.iou_gain == 0.0 {
            return Ok(None);
        }
        Ok(Some(iou_distill_loss(student_iou_raw, iou_prob, anchor_w, tss, cfg.iou_gain)?))
    }

    pub(super) fn iou_loss_device(
        &self,
        student_iou_raw: &Tensor,
        inv_tss: &Tensor,
        cfg: &DistillConfig,
    ) -> Result<Option<Tensor>> {
        let Some((iou_prob, anchor_w)) = &self.iou else {
            return Ok(None);
        };
        if cfg.iou_gain == 0.0 {
            return Ok(None);
        }
        Ok(Some(iou_distill_loss_with_inv_normaliser(
            student_iou_raw,
            iou_prob,
            anchor_w,
            inv_tss,
            cfg.iou_gain,
        )?))
    }

    fn eval_loss_device(
        &self,
        (bx, cx): (&Tensor, &Tensor),
        inv_tss: &Tensor,
        cfg: &DistillConfig,
        asg: Option<&folo_gpu::detect::Assignment>,
        cross: bool,
    ) -> Result<(Tensor, Tensor)> {
        let want_verify = cfg.gt_verify && (!cross || cfg.cross_kd_gain > 0.0);
        let TeacherBatchKind::Raw { box_raw: tb, cls_raw: tc, .. } = &self.kind else {
            return Err(Error::Config("internal: device distillation called on host teacher targets".into()));
        };
        if want_verify && asg.is_none() {
            return Err(Error::Config("distill.gt_verify requires the supervised assignment".into()));
        }
        if cross {
            Ok(cross_kd_loss_fused_device(bx, cx, tb, tc, inv_tss, cfg, asg)?)
        } else {
            Ok(distill_loss_fused_device(bx, cx, tb, tc, inv_tss, cfg, asg)?)
        }
    }

    pub(super) fn loss_device(
        &self,
        bx: &Tensor,
        cx: &Tensor,
        inv_tss: &Tensor,
        cfg: &DistillConfig,
        asg: Option<&folo_gpu::detect::Assignment>,
    ) -> Result<(Tensor, Tensor)> {
        self.eval_loss_device((bx, cx), inv_tss, cfg, asg, false)
    }

    pub(super) fn cross_loss_device(
        &self,
        cross_out: &TeacherOutput,
        inv_tss: &Tensor,
        cfg: &DistillConfig,
        asg: Option<&folo_gpu::detect::Assignment>,
    ) -> Result<(Tensor, Tensor)> {
        self.eval_loss_device((&cross_out.box_raw, &cross_out.cls_raw), inv_tss, cfg, asg, true)
    }

    fn eval_loss(
        &self,
        (bx, cx): (&Tensor, &Tensor),
        anchors: &crate::decode::Anchors,
        tss: f32,
        cfg: &DistillConfig,
        asg: Option<&DistillAssignment>,
        cross: bool,
    ) -> Result<DistillLoss> {
        let want_verify = cfg.gt_verify && (!cross || cfg.cross_kd_gain > 0.0);
        let eval_host =
            |t: &DistillTargets, tb: Option<&Tensor>, r: usize, h: Option<&crate::loss::BatchAssignment>| {
                let vw = if want_verify {
                    let (Some(tb), Some(a)) = (tb, h) else {
                        return Err(Error::Config(
                            "distill.gt_verify requires the supervised assignment and teacher box outputs"
                                .into(),
                        ));
                    };
                    Some(gt_verify_weights_cpu(bx, tb, anchors, a, r)?)
                } else {
                    None
                };
                Ok(if cross {
                    cross_kd_loss_with_context(bx, cx, t, tss, cfg, h, vw.as_ref())?
                } else {
                    distill_loss_with_context(bx, cx, t, tss, cfg, h, vw.as_ref())?
                })
            };
        let eval_fused = |tb: &Tensor, tc: &Tensor, da: Option<&folo_gpu::detect::Assignment>| {
            Ok(if cross {
                cross_kd_loss_fused_with_context(bx, cx, tb, tc, tss, cfg, da)?
            } else {
                distill_loss_fused_with_context(bx, cx, tb, tc, tss, cfg, da)?
            })
        };
        match (&self.kind, asg) {
            (TeacherBatchKind::Raw { box_raw: tb, cls_raw: tc, .. }, Some(DistillAssignment::Device(da))) => {
                eval_fused(tb, tc, Some(da))
            }
            (
                TeacherBatchKind::Raw { box_raw: tb, cls_raw: tc, reg_max },
                Some(DistillAssignment::Host(h)),
            ) => {
                let targets = {
                    let _g = no_grad();
                    DistillTargets::new(&TeacherView::new(tb, tc, *reg_max, cfg.temperature)?)?
                };
                eval_host(&targets, Some(tb), *reg_max, Some(h))
            }
            (TeacherBatchKind::Raw { box_raw: tb, cls_raw: tc, .. }, None) => {
                if want_verify {
                    return Err(Error::Config("distill.gt_verify requires the supervised assignment".into()));
                }
                eval_fused(tb, tc, None)
            }
            (TeacherBatchKind::Targets { targets, raw_box, reg_max }, host) => match host {
                Some(DistillAssignment::Device(_)) => Err(Error::Config(
                    "internal: device assignment paired with host distillation targets".into(),
                )),
                Some(DistillAssignment::Host(h)) => eval_host(targets, raw_box.as_ref(), *reg_max, Some(h)),
                None => eval_host(targets, raw_box.as_ref(), *reg_max, None),
            },
        }
    }

    pub(super) fn loss(
        &self,
        bx: &Tensor,
        cx: &Tensor,
        anchors: &crate::decode::Anchors,
        tss: f32,
        cfg: &DistillConfig,
        asg: Option<&DistillAssignment>,
    ) -> Result<DistillLoss> {
        self.eval_loss((bx, cx), anchors, tss, cfg, asg, false)
    }

    /// Compute the zero-adapter CrossKD loss for `cross_out` (produced by [`Teacher::cross_forward`])
    /// against this batch's teacher targets, automatically using fused GPU kernels when available.
    pub fn cross_loss(
        &self,
        cross_out: &TeacherOutput,
        anchors: &crate::decode::Anchors,
        tss: f32,
        cfg: &DistillConfig,
        asg: Option<&DistillAssignment>,
    ) -> Result<DistillLoss> {
        self.eval_loss((&cross_out.box_raw, &cross_out.cls_raw), anchors, tss, cfg, asg, true)
    }
}
