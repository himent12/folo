//! The frozen teacher of a distillation run (`TrainConfig.distill`, docs/MODEL.md §8.9).

use std::path::{Path, PathBuf};

use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::Module;
use folo_nn::io::ModelFile;

use crate::error::{Error, Result};
use crate::loss::DistillAssignment;
use crate::loss::distill::{
    DistillConfig, DistillLoss, DistillTargets, TeacherView, cross_kd_loss_fused_with_context,
    cross_kd_loss_with_context, distill_loss_fused_with_context, distill_loss_with_context, fused_supported,
    gt_verify_weights_cpu,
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
/// published names) resolves each entry in order for equal-weight multi-teacher ensembling.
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
        let summary = if models.len() == 1 {
            format!(
                "distilling from {} ({}, {} parameters, {dtype}): cls_gain {}, dfl_gain {}, temperature {}{cwd_note}{cross_note}",
                showns[0],
                primary.arch(),
                primary.num_parameters(),
                cfg.cls_gain,
                cfg.dfl_gain,
                cfg.temperature
            )
        } else {
            let total_params: usize = models.iter().map(Module::num_parameters).sum();
            let desc: Vec<String> =
                showns.iter().zip(&models).map(|(s, m)| format!("{s} ({})", m.arch())).collect();
            format!(
                "distilling from {}-teacher ensemble [{}] ({total_params} total parameters, {dtype}): cls_gain {}, dfl_gain {}, temperature {}{cwd_note}{cross_note}",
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
        Ok((Self { models, dtype, cfg: cfg.clone() }, logs))
    }

    /// Number of frozen teacher models in this teacher or ensemble (`>= 1`).
    #[allow(dead_code)]
    pub fn num_teachers(&self) -> usize {
        self.models.len()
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
        let (box_raw, cls_raw, reg_max, pyramid) = if self.models.len() == 1 {
            if want_pyramid {
                let (det, pyr) = self.models[0].forward_head_with_pyramid(&x_t, HeadMode::O2m)?;
                (det.head.box_raw, det.head.cls_raw, det.head.reg_max, Some(pyr))
            } else {
                let det = self.models[0].forward_head(&x_t, HeadMode::O2m)?;
                (det.head.box_raw, det.head.cls_raw, det.head.reg_max, None)
            }
        } else {
            let (det0, pyr0) = if want_pyramid {
                let (d, p) = self.models[0].forward_head_with_pyramid(&x_t, HeadMode::O2m)?;
                (d, Some(p))
            } else {
                (self.models[0].forward_head(&x_t, HeadMode::O2m)?, None)
            };
            let reg_max = det0.head.reg_max;
            let mut box_sum = det0.head.box_raw.to_dtype(DType::F32)?;
            let mut cls_sum = det0.head.cls_raw.to_dtype(DType::F32)?;
            for m in &self.models[1..] {
                let det = m.forward_head(&x_t, HeadMode::O2m)?;
                box_sum = box_sum.add(&det.head.box_raw.to_dtype(DType::F32)?)?;
                cls_sum = cls_sum.add(&det.head.cls_raw.to_dtype(DType::F32)?)?;
            }
            let inv_n = 1.0 / self.models.len() as f32;
            (box_sum.mul_scalar(inv_n)?, cls_sum.mul_scalar(inv_n)?, reg_max, pyr0)
        };
        let kind = if fused_supported(&cls_raw, reg_max) {
            TeacherBatchKind::Raw { box_raw, cls_raw, reg_max }
        } else {
            let view = TeacherView::new(&box_raw, &cls_raw, reg_max, self.cfg.temperature)?;
            let raw_box = self.cfg.gt_verify.then_some(box_raw);
            TeacherBatchKind::Targets { targets: DistillTargets::new(&view)?, raw_box, reg_max }
        };
        Ok(TeacherBatch { kind, pyramid })
    }

    /// True when primary teacher 0 is a FOLO v2 model whose `LazyAlignHead` matches the student's
    /// `(c_box, c_cls)` widths for zero-adapter Box + Cls CrossKD (`docs/MODEL.md` §11.1).
    #[allow(dead_code)]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::v2::{FoloV2Config, FoloV2Model};
    use folo_core::rng::Rng;
    use folo_test_support::TestDir;

    #[test]
    fn retired_teachers_resolve_only_from_the_original_cached_file() {
        let cache = TestDir::new("teacher-cache");
        for name in ["folo-s-coco", "folo-n-coco-v6-f16", "folo2-s-plus-coco"] {
            assert!(folo_api::weights::find(name).is_none());
            assert!(resolve_teacher_in(name, &cache).unwrap_err().to_string().contains("retired"));
            let saved = cache.join(format!("{name}.folo"));
            std::fs::write(&saved, []).unwrap();
            assert_eq!(resolve_teacher_in(name, &cache).unwrap(), saved);
        }
        std::fs::write(cache.join("folo-n-coco-v7.folo"), []).unwrap();
        assert!(resolve_teacher_in("folo-n-coco-v7", &cache).is_err());
    }

    #[test]
    fn teacher_supports_cross_kd_and_cross_forward_grad_flow() {
        use crate::loss::distill::DistillAdapters;
        use crate::model::FoloModel;

        let dir = TestDir::new("teacher-cross-kd");
        let mut rng = Rng::seed(77);
        let teacher_v2 = FoloV2Model::with_rng(FoloV2Config::new("s", 3).unwrap(), &mut rng).unwrap();
        let t_path = dir.join("folo2-s.folo");
        teacher_v2.save(&t_path).unwrap();

        let student_v2 = FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap(), &mut rng).unwrap();
        let student_det =
            Detector::from(FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap(), &mut rng).unwrap());
        let mut cfg = DistillConfig::new(t_path.to_string_lossy().as_ref());
        cfg.cross_kd_gain = 0.5;
        let (teacher, logs) = Teacher::load(&cfg, &student_det, Device::Cpu, false, false, None).unwrap();
        assert!(logs.iter().any(|(_, m)| m.contains("cross_kd_gain 0.5") && !m.contains("1x1 adapted")));
        assert!(teacher.supports_cross_kd(student_v2.head.c_box, student_v2.head.c_cls));
        assert!(!teacher.supports_cross_kd(48, 96));

        // Non-v2 student is still rejected when cross_kd_gain > 0.
        let v1_det = Detector::from(
            FoloModel::with_rng(folo_nn::io::ModelConfig::new("n", 3).unwrap(), &mut rng).unwrap(),
        );
        assert!(Teacher::load(&cfg, &v1_det, Device::Cpu, false, false, None).is_err());

        // Zero-adapter fast path (`folo2-s` -> `folo2-n`, both c_box=32, c_cls=64).
        let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);
        let t_batch = teacher.batch(&x).unwrap();
        let (out, cross_feats) = student_v2.forward_with_cross_features(&x).unwrap();
        let cross_out = teacher.cross_forward(&cross_feats).unwrap();
        let loss = t_batch.cross_loss(&cross_out, &out.anchors, 4.0, &cfg, None).unwrap();
        assert!(loss.is_finite() && (loss.cls > 0.0 || loss.dfl > 0.0));
        let grads = loss.total.backward().unwrap();
        assert!(grads.get(&student_v2.backbone.stem.conv.conv.weight).is_some());
        for m in &teacher.models {
            for p in m.parameters() {
                assert!(grads.get(&p).is_none(), "teacher parameters must never accumulate grads");
            }
        }

        // Cross-scale adapted CrossKD (`folo2-l` c_box=64, c_cls=128 -> `folo2-n` c_box=32, c_cls=64).
        let mut teacher_l = FoloV2Model::with_rng(FoloV2Config::new("l", 3).unwrap(), &mut rng).unwrap();
        teacher_l.fuse().unwrap();
        let tl_path = dir.join("folo2-l.folo");
        teacher_l.save(&tl_path).unwrap();
        let mut l_cfg = DistillConfig::new(tl_path.to_string_lossy().as_ref());
        l_cfg.cross_kd_gain = 0.5;
        let (l_teacher, l_logs) =
            Teacher::load(&l_cfg, &student_det, Device::Cpu, false, false, None).unwrap();
        assert!(l_logs.iter().any(|(_, m)| m.contains("cross_kd_gain 0.5 (1x1 adapted)")));
        let adapters = DistillAdapters::new(
            None,
            Some((
                (student_v2.head.c_box, student_v2.head.c_cls),
                l_teacher.primary_v2_head_widths().unwrap(),
            )),
            &mut rng,
        )
        .unwrap();
        let l_batch = l_teacher.batch(&x).unwrap();
        let (l_out, s_cross) = student_v2.forward_with_cross_features(&x).unwrap();
        let adapted = adapters.project_cross_features(&s_cross).unwrap();
        let l_cross_out = l_teacher.cross_forward(&adapted).unwrap();
        let l_loss = l_batch.cross_loss(&l_cross_out, &l_out.anchors, 4.0, &l_cfg, None).unwrap();
        assert!(l_loss.is_finite() && (l_loss.cls > 0.0 || l_loss.dfl > 0.0));
        let l_grads = l_loss.total.backward().unwrap();
        assert!(l_grads.get(&student_v2.backbone.stem.conv.conv.weight).is_some());
        for p in adapters.parameters() {
            assert!(l_grads.get(&p).is_some(), "CrossKD adapter param must receive gradients");
        }
        for m in &l_teacher.models {
            for p in m.parameters() {
                assert!(l_grads.get(&p).is_none(), "teacher parameters must never accumulate grads");
            }
        }
    }

    #[test]
    fn multi_teacher_ensemble_resolves_and_averages_raw_logits_in_f32() {
        let dir = TestDir::new("teacher-ensemble");
        let mut rng = Rng::seed(99);
        let t1 = FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap(), &mut rng).unwrap();
        let t2 = FoloV2Model::with_rng(FoloV2Config::new("s", 3).unwrap(), &mut rng).unwrap();
        let p1 = dir.join("t1.folo");
        let p2 = dir.join("t2.folo");
        t1.save(&p1).unwrap();
        t2.save(&p2).unwrap();

        // Comma-separated parsing, whitespace trimming, empty-entry rejection, and literal comma file.
        let list = format!("{}, {}", p1.display(), p2.display());
        assert_eq!(resolve_teachers_in(&list, &dir).unwrap(), vec![p1.clone(), p2.clone()]);
        assert!(resolve_teachers_in(&format!("{},", p1.display()), &dir).is_err());
        assert!(resolve_teachers_in(&format!(",{}", p2.display()), &dir).is_err());
        let comma_file = dir.join("a,b.folo");
        t1.save(&comma_file).unwrap();
        assert_eq!(
            resolve_teachers_in(comma_file.to_string_lossy().as_ref(), &dir).unwrap(),
            vec![comma_file]
        );

        let student_det =
            Detector::from(FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap(), &mut rng).unwrap());
        let mut cfg = DistillConfig::new(format!("{},{}", p1.display(), p2.display()));
        cfg.cwd_gain = 0.5;
        let (ens, logs) = Teacher::load(&cfg, &student_det, Device::Cpu, false, false, None).unwrap();
        assert_eq!(ens.num_teachers(), 2);
        assert!(logs.iter().any(|(_, m)| m.contains("2-teacher ensemble")));
        assert!(logs.iter().any(|(_, m)| m.contains("CWD target primary teacher 0")));

        // Verify exact F32 raw logit averaging against manually averaged individual teachers.
        let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);
        let batch = ens.batch(&x).unwrap();
        let (o1, pyr1, o2) = {
            let _g = no_grad();
            let (o1, pyr1) = ens.models[0].forward_head_with_pyramid(&x, HeadMode::O2m).unwrap();
            let o2 = ens.models[1].forward_head(&x, HeadMode::O2m).unwrap();
            (o1, pyr1, o2)
        };
        let avg_box = o1.head.box_raw.add(&o2.head.box_raw).unwrap().mul_scalar(0.5).unwrap();
        let avg_cls = o1.head.cls_raw.add(&o2.head.cls_raw).unwrap().mul_scalar(0.5).unwrap();
        let want_targets = DistillTargets::new(
            &TeacherView::new(&avg_box, &avg_cls, o1.head.reg_max, cfg.temperature).unwrap(),
        )
        .unwrap();

        let (sb, sc) = (
            Tensor::randn(o1.head.box_raw.shape().clone(), 0.0, 1.0, &mut rng),
            Tensor::randn(o1.head.cls_raw.shape().clone(), 0.0, 1.0, &mut rng),
        );
        let got_loss = batch.loss(&sb, &sc, &o1.head.anchors, 4.0, &cfg, None).unwrap();
        let want_loss = crate::loss::distill::distill_loss(&sb, &sc, &want_targets, 4.0, &cfg).unwrap();
        assert!((got_loss.cls - want_loss.cls).abs() < 1e-6);
        assert!((got_loss.dfl - want_loss.dfl).abs() < 1e-6);

        // Pyramid targets primary teacher 0 identically.
        let got_pyr = batch.pyramid().expect("CWD enabled returns primary teacher 0 pyramid");
        for l in 0..3 {
            assert_eq!(got_pyr[l].to_vec::<f32>().unwrap(), pyr1[l].to_vec::<f32>().unwrap());
        }
    }

    #[test]
    fn multi_scale_splits_teacher_plan_limit_across_ensemble() {
        let dir = TestDir::new("teacher-ms-plan-limit");
        let mut rng = Rng::seed(123);
        let mut m = FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap(), &mut rng).unwrap();
        m.fuse().unwrap();
        let p = dir.join("t.folo");
        m.save(&p).unwrap();
        let ps = p.to_string_lossy().into_owned();
        let student =
            Detector::from(FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap(), &mut rng).unwrap());

        // Fixed scale leaves plan limit unbounded (`None`).
        let (fixed, _) =
            Teacher::load(&DistillConfig::new(&ps), &student, Device::Cpu, false, false, None).unwrap();
        assert_eq!(fixed.models[0].forward_plan_limit(), None);

        // Multi-scale divides `MAX_MULTISCALE_TEACHER_PLANS` evenly across K teachers, floored at 1.
        for (k, want) in [
            (1usize, MAX_MULTISCALE_TEACHER_PLANS),
            (2, (MAX_MULTISCALE_TEACHER_PLANS / 2).max(1)),
            (3, (MAX_MULTISCALE_TEACHER_PLANS / 3).max(1)),
            (MAX_MULTISCALE_TEACHER_PLANS + 2, 1),
        ] {
            let spec = vec![ps.as_str(); k].join(",");
            let (t, _) =
                Teacher::load(&DistillConfig::new(spec), &student, Device::Cpu, false, true, None).unwrap();
            assert_eq!(t.num_teachers(), k);
            for model in &t.models {
                assert_eq!(model.forward_plan_limit(), Some(want), "K={k}");
            }
        }
    }
}
