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

/// Resolve `distill.teacher` to a `.folo` file or cached published weights.
pub fn resolve_teacher(teacher: &str) -> Result<PathBuf> {
    resolve_teacher_in(teacher, &folo_api::weights::cache_dir())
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
    model: Detector,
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
        let path = resolve_teacher(&cfg.teacher)?;
        if let Some(dir) = run_dir {
            refuse_own_checkpoint(&path, dir)?;
        }
        let shown = folo_api::json::path(&path);
        let file = ModelFile::open(&path)?;
        let dtype = if amp && !device.is_cpu() { DType::F16 } else { DType::F32 };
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
            model.set_forward_plan_limit(Some(MAX_MULTISCALE_TEACHER_PLANS));
        }
        if cfg.cross_kd_gain > 0.0 {
            let ok = match (model.as_v2(), student.as_v2()) {
                (Some(tv2), Some(sv2)) => {
                    tv2.head.c_box == sv2.head.c_box && tv2.head.c_cls == sv2.head.c_cls
                }
                _ => false,
            };
            if !ok {
                return Err(Error::Config(format!(
                    "distill.cross_kd_gain ({}) requires a FOLO v2 teacher and student with matching c_box and c_cls (teacher {}, student {})",
                    cfg.cross_kd_gain,
                    model.arch(),
                    student.arch()
                )));
            }
        }
        let cross_note = if cfg.cross_kd_gain > 0.0 {
            format!(", cross_kd_gain {}", cfg.cross_kd_gain)
        } else {
            String::new()
        };
        let mut logs = vec![(
            folo_api::LogLevel::Info,
            format!(
                "distilling from {shown} ({}, {} parameters, {dtype}): cls_gain {}, dfl_gain {}, temperature {}{cross_note}",
                model.arch(),
                model.num_parameters(),
                cfg.cls_gain,
                cfg.dfl_gain,
                cfg.temperature
            ),
        )];
        if model.classes() != student.classes() {
            logs.push((
                folo_api::LogLevel::Warn,
                format!(
                    "the teacher's class names differ from the dataset's (teacher {:?}, dataset {:?}); classes are matched by index",
                    model.classes(),
                    student.classes()
                ),
            ));
        }
        Ok((Self { model, dtype, cfg: cfg.clone() }, logs))
    }

    pub(super) fn batch(&self, x: &Tensor) -> Result<TeacherBatch> {
        let _g = no_grad();
        let out = self.model.forward_head(&x.to_dtype(self.dtype)?, HeadMode::O2m)?.head;
        if fused_supported(&out.cls_raw, out.reg_max) {
            return Ok(TeacherBatch::Raw {
                box_raw: out.box_raw,
                cls_raw: out.cls_raw,
                reg_max: out.reg_max,
            });
        }
        let view = TeacherView::new(&out.box_raw, &out.cls_raw, out.reg_max, self.cfg.temperature)?;
        let raw_box = self.cfg.gt_verify.then_some(out.box_raw);
        Ok(TeacherBatch::Targets { targets: DistillTargets::new(&view)?, raw_box, reg_max: out.reg_max })
    }

    /// True when this teacher is a FOLO v2 model whose `LazyAlignHead` matches the student's
    /// `(c_box, c_cls)` widths for zero-adapter Box + Cls CrossKD (`docs/MODEL.md` §11.1).
    pub fn supports_cross_kd(&self, student_c_box: usize, student_c_cls: usize) -> bool {
        self.model.as_v2().is_some_and(|v2| v2.head.c_box == student_c_box && v2.head.c_cls == student_c_cls)
    }

    /// Run this frozen teacher's `o2m` head tail (`box.conv1 -> box.out`, `cls.conv0 -> cls.out`) on the
    /// student's [`CrossKdFeatures`]. Teacher weights remain strictly detached while autograd gradients
    /// flow cleanly back into `feats`.
    pub fn cross_forward(&self, feats: &CrossKdFeatures) -> Result<TeacherOutput> {
        let Some(v2) = self.model.as_v2() else {
            return Err(Error::Config(format!(
                "CrossKD requires a FOLO v2 teacher, got {}",
                self.model.arch()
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

pub(super) enum TeacherBatch {
    Raw { box_raw: Tensor, cls_raw: Tensor, reg_max: usize },
    Targets { targets: DistillTargets, raw_box: Option<Tensor>, reg_max: usize },
}

impl TeacherBatch {
    pub(super) fn is_host_targets(&self) -> bool {
        matches!(self, Self::Targets { .. })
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
        match (self, asg) {
            (Self::Raw { box_raw: tb, cls_raw: tc, .. }, Some(DistillAssignment::Device(da))) => {
                eval_fused(tb, tc, Some(da))
            }
            (Self::Raw { box_raw: tb, cls_raw: tc, reg_max }, Some(DistillAssignment::Host(h))) => {
                let targets = {
                    let _g = no_grad();
                    DistillTargets::new(&TeacherView::new(tb, tc, *reg_max, cfg.temperature)?)?
                };
                eval_host(&targets, Some(tb), *reg_max, Some(h))
            }
            (Self::Raw { box_raw: tb, cls_raw: tc, .. }, None) => {
                if want_verify {
                    return Err(Error::Config("distill.gt_verify requires the supervised assignment".into()));
                }
                eval_fused(tb, tc, None)
            }
            (Self::Targets { targets, raw_box, reg_max }, host) => match host {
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
        assert!(logs.iter().any(|(_, m)| m.contains("cross_kd_gain 0.5")));
        assert!(teacher.supports_cross_kd(student_v2.head.c_box, student_v2.head.c_cls));
        assert!(!teacher.supports_cross_kd(48, 96));

        // Mismatched student scale (`folo2-m` has c_box=48, c_cls=96) is rejected when cross_kd_gain > 0.
        let m_det =
            Detector::from(FoloV2Model::with_rng(FoloV2Config::new("m", 3).unwrap(), &mut rng).unwrap());
        assert!(Teacher::load(&cfg, &m_det, Device::Cpu, false, false, None).is_err());

        // End-to-end `batch` + `forward_with_cross_features` + `cross_forward` + `cross_loss` + `backward`.
        let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);
        let t_batch = teacher.batch(&x).unwrap();
        let (out, cross_feats) = student_v2.forward_with_cross_features(&x).unwrap();
        let cross_out = teacher.cross_forward(&cross_feats).unwrap();
        let loss = t_batch.cross_loss(&cross_out, &out.anchors, 4.0, &cfg, None).unwrap();
        assert!(loss.is_finite() && (loss.cls > 0.0 || loss.dfl > 0.0));
        let grads = loss.total.backward().unwrap();
        assert!(grads.get(&student_v2.backbone.stem.conv.conv.weight).is_some());
        for p in teacher.model.parameters() {
            assert!(grads.get(&p).is_none(), "teacher parameters must never accumulate grads");
        }
    }
}
