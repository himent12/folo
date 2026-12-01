//! The frozen teacher of a distillation run (`TrainConfig.distill`, docs/MODEL.md §8.9).

use std::path::{Path, PathBuf};

use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::Module;
use folo_nn::io::ModelFile;

use crate::error::{Error, Result};
use crate::loss::DistillAssignment;
use crate::loss::distill::{
    DistillConfig, DistillLoss, DistillTargets, TeacherView, distill_loss_fused_with_context,
    distill_loss_with_context, fused_supported, gt_verify_weights_cpu,
};
use crate::model::{Detector, HeadMode};

/// Resolve `distill.teacher` to a `.folo` file or cached published weights.
pub fn resolve_teacher(teacher: &str) -> Result<PathBuf> {
    let p = Path::new(teacher);
    if p.is_file() {
        return Ok(p.to_path_buf());
    }
    if let Some(w) = folo_api::weights::find(teacher) {
        let path = folo_api::weights::cache_dir().join(w.asset);
        if path.is_file() {
            return Ok(path);
        }
        return Err(Error::Config(format!(
            "the teacher `{teacher}` (distill.teacher) is not downloaded ({} does not exist); run `folo weights pull {teacher}`",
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

pub(super) struct Teacher {
    model: Detector,
    dtype: DType,
    cfg: DistillConfig,
}

impl Teacher {
    pub(super) fn load(
        cfg: &DistillConfig,
        student: &Detector,
        device: Device,
        amp: bool,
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
            ("strides", format!("{:?}", model.strides()), format!("{:?}", student.strides())),
        ] {
            if t != s {
                return Err(Error::Config(format!(
                    "the teacher {shown} has {what} {t}, the student {s}: distillation needs a teacher with the student's number of classes, reg_max and strides (distill.teacher)"
                )));
            }
        }
        model.set_forward_plans(true);
        let mut logs = vec![(
            folo_api::LogLevel::Info,
            format!(
                "distilling from {shown} ({}, {} parameters, {dtype}): cls_gain {}, dfl_gain {}, temperature {}",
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
}

pub(super) enum TeacherBatch {
    Raw { box_raw: Tensor, cls_raw: Tensor, reg_max: usize },
    Targets { targets: DistillTargets, raw_box: Option<Tensor>, reg_max: usize },
}

impl TeacherBatch {
    pub(super) fn is_host_targets(&self) -> bool {
        matches!(self, Self::Targets { .. })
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
        let eval_host =
            |t: &DistillTargets, tb: Option<&Tensor>, r: usize, h: Option<&crate::loss::BatchAssignment>| {
                let vw = if cfg.gt_verify {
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
                Ok(distill_loss_with_context(bx, cx, t, tss, cfg, h, vw.as_ref())?)
            };
        match (self, asg) {
            (Self::Raw { box_raw: tb, cls_raw: tc, .. }, Some(DistillAssignment::Device(da))) => {
                Ok(distill_loss_fused_with_context(bx, cx, tb, tc, tss, cfg, Some(da))?)
            }
            (Self::Raw { box_raw: tb, cls_raw: tc, reg_max }, Some(DistillAssignment::Host(h))) => {
                let targets = {
                    let _g = no_grad();
                    DistillTargets::new(&TeacherView::new(tb, tc, *reg_max, cfg.temperature)?)?
                };
                eval_host(&targets, Some(tb), *reg_max, Some(h))
            }
            (Self::Raw { box_raw: tb, cls_raw: tc, .. }, None) => {
                if cfg.gt_verify {
                    return Err(Error::Config("distill.gt_verify requires the supervised assignment".into()));
                }
                Ok(distill_loss_fused_with_context(bx, cx, tb, tc, tss, cfg, None)?)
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
}
