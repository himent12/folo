//! Frozen [`folo_vision::FoloV2Model`] vision teacher pseudo-labeling for adapting
//! [`crate::FoloOmniModel`] on unlabeled or partially-labeled raw video datasets.
//!
//! Wraps a strictly frozen (`eval()`, `requires_grad = false`, never registered with any
//! optimizer) `FoloV2Model`, converts Omni `[-1, 1]` `[B, 3, H, W]` pixel frames into `[0, 1]`
//! inputs under `no_grad()` + `with_autocast(false)`, decodes detections with NMS and optional
//! `iou_head` fusion, remaps teacher class IDs into student Omni class IDs, filters non-finite
//! or tiny boxes, and emits deterministic `Vec<Vec<FrameBox>>` ordered by descending score with
//! canonical tie-breaking.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::FrameBox;
use folo_nn::Module;
use folo_vision::model::HeadMode;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::nms::{Detection, NmsConfig};
use serde::{Deserialize, Serialize};

use super::batch::BatchFrameBoxes;
use crate::config::OmniModelConfig;
use crate::error::{
    OmniError, Result, check_ge1, check_nonneg_f32, check_prob_f32, check_unit_open_hi_f32,
    check_unit_open_lo_f32, ensure_omni,
};

/// Configuration for frozen [`FoloV2Model`] vision-teacher pseudo-labeling during
/// [`super::OmniTrainer`] training.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VisionTeacherConfig {
    /// Enable frozen vision teacher pseudo-labeling (default `false` — exact legacy no-op).
    pub enabled: bool,
    /// Confidence threshold in `(0.0, 1.0)` for keeping teacher detections (default `0.35`).
    pub conf_threshold: f32,
    /// NMS IoU threshold in `(0.0, 1.0]` for one-to-many (`HeadMode::O2m`) teacher post-processing
    /// (default `0.55`). Has no effect when the teacher uses its one-to-one (`HeadMode::O2o`) head,
    /// which selects top-k detections without NMS.
    pub nms_iou: f32,
    /// Maximum pseudo-label detections kept per frame (`>= 1`, default `64`).
    pub max_detections: usize,
    /// IoU quality fusion exponent in `[0.0, 1.0]` for `FoloV2Model` heads with `iou_head` (default `0.5`).
    pub iou_alpha: f32,
    /// Minimum normalized box width and height in `[0.0, 1.0)` (default `0.01`); smaller boxes are dropped.
    pub min_box_side_norm: f32,
    /// Multiplier (`>= 0.0`, finite, default `0.5`) scaling the detection loss weight on steps that
    /// use teacher pseudo-labels so noisy pseudo-labels do not destabilize world dynamics.
    pub pseudo_label_weight: f32,
    /// When `false` (default), preserve real ground-truth `FrameBox` annotations whenever a frame
    /// already supplies them and only generate pseudo-boxes for unlabeled/empty frames.
    pub override_ground_truth: bool,
    /// Optional deterministic mapping from teacher class index (`0..teacher_nc`) to student Omni
    /// class index (`Some(student_class_id)` or `None` to ignore that teacher class).
    ///
    /// When `None`, teacher class names must match student class names (when present) and teacher
    /// class count must match student `num_classes`.
    pub class_map: Option<Vec<Option<u32>>>,
}

impl Default for VisionTeacherConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            conf_threshold: 0.35,
            nms_iou: 0.55,
            max_detections: 64,
            iou_alpha: 0.5,
            min_box_side_norm: 0.01,
            pseudo_label_weight: 0.5,
            override_ground_truth: false,
            class_map: None,
        }
    }
}

impl VisionTeacherConfig {
    /// Validate every threshold, weight, and class-map invariant.
    pub fn validate(&self) -> Result<()> {
        const C: &str = "VisionTeacherConfig";
        ensure_omni!(
            self.conf_threshold.is_finite() && self.conf_threshold > 0.0 && self.conf_threshold < 1.0,
            "{C}: conf_threshold must be finite and in (0.0, 1.0), got {}",
            self.conf_threshold
        );
        check_unit_open_lo_f32(C, "nms_iou", self.nms_iou)?;
        check_ge1(C, "max_detections", self.max_detections)?;
        check_prob_f32(C, "iou_alpha", self.iou_alpha)?;
        check_unit_open_hi_f32(C, "min_box_side_norm", self.min_box_side_norm)?;
        check_nonneg_f32(C, "pseudo_label_weight", self.pseudo_label_weight)?;
        if let Some(ref map) = self.class_map {
            ensure_omni!(!map.is_empty(), "{C}: class_map must not be empty");
            ensure_omni!(
                map.iter().any(Option::is_some),
                "{C}: class_map must map at least one teacher class to a student class (all entries are None)"
            );
        }
        Ok(())
    }

    /// Exact bitwise equality across all fields (used by checkpoint resume compatibility checks).
    pub(crate) fn eq_exact(&self, other: &Self) -> bool {
        self.enabled == other.enabled
            && self.conf_threshold.to_bits() == other.conf_threshold.to_bits()
            && self.nms_iou.to_bits() == other.nms_iou.to_bits()
            && self.max_detections == other.max_detections
            && self.iou_alpha.to_bits() == other.iou_alpha.to_bits()
            && self.min_box_side_norm.to_bits() == other.min_box_side_norm.to_bits()
            && self.pseudo_label_weight.to_bits() == other.pseudo_label_weight.to_bits()
            && self.override_ground_truth == other.override_ground_truth
            && self.class_map == other.class_map
    }
}

/// Boxes for a single frame slot, including which rows came from the teacher
/// even when the teacher found no objects.
pub(super) struct SlotLabels {
    pub boxes: Option<BatchFrameBoxes>,
    pub pseudo: Option<Vec<bool>>,
}

/// Strictly frozen [`FoloV2Model`] teacher producing deterministic normalized [`FrameBox`]
/// pseudo-labels from `[-1, 1]` Omni pixel frames.
pub struct FrozenVisionTeacher {
    model: FoloV2Model,
    teacher_classes: Vec<String>,
    student_classes: Vec<String>,
    resolved_class_map: Vec<Option<u32>>,
    config: VisionTeacherConfig,
}

impl FrozenVisionTeacher {
    /// Wrap and strictly freeze `model` (cloning its weights/buffers into independent eval-mode
    /// storage with `requires_grad(false)` on every parameter) after validating device/dtype
    /// consistency, F16 backend capability, RGB input channels, config bounds, and teacher →
    /// student class alignment.
    ///
    /// When `teacher_classes` is empty and `model.classes()` is non-empty, the detector's stored
    /// class metadata is used automatically.
    pub fn new(
        model: FoloV2Model,
        teacher_classes: Vec<String>,
        student_classes: &[String],
        cfg: VisionTeacherConfig,
    ) -> Result<Self> {
        cfg.validate()?;
        let mcfg = model.config();
        ensure_omni!(
            mcfg.in_channels == 3,
            "FrozenVisionTeacher: FoloV2Model must have in_channels=3 (RGB), got {}",
            mcfg.in_channels
        );
        let teacher_nc = mcfg.num_classes;
        ensure_omni!(teacher_nc >= 1, "FrozenVisionTeacher: FoloV2Model must have num_classes >= 1");

        let dev = model.device();
        let dt = model.dtype();
        ensure_omni!(
            matches!(dt, DType::F32 | DType::F16),
            "FrozenVisionTeacher: FoloV2Model dtype must be F32 or F16, got {dt:?}"
        );
        ensure_omni!(
            dt == DType::F32 || folo_core::backend::computes_f16(dev),
            "FrozenVisionTeacher: F16 teacher weights are unsupported on device {dev:?}; convert the teacher to F32 or run on an F16-capable GPU"
        );
        for nt in model.named_tensors() {
            ensure_omni!(
                nt.tensor.device() == dev,
                "FrozenVisionTeacher: tensor `{}` device ({:?}) != model device ({dev:?})",
                nt.name,
                nt.tensor.device()
            );
            if nt.tensor.dtype().is_float() {
                ensure_omni!(
                    nt.tensor.dtype() == dt,
                    "FrozenVisionTeacher: float tensor `{}` dtype ({:?}) != model dtype ({dt:?})",
                    nt.name,
                    nt.tensor.dtype()
                );
            }
        }

        let effective_teacher_classes = if teacher_classes.is_empty() && !model.classes().is_empty() {
            model.classes().to_vec()
        } else {
            teacher_classes
        };

        if !effective_teacher_classes.is_empty() {
            ensure_omni!(
                effective_teacher_classes.len() == teacher_nc,
                "FrozenVisionTeacher: teacher_classes len {} != FoloV2Model num_classes {teacher_nc}",
                effective_teacher_classes.len()
            );
        }

        let resolved_class_map = if let Some(ref map) = cfg.class_map {
            ensure_omni!(
                map.len() == teacher_nc,
                "FrozenVisionTeacher: class_map len {} != FoloV2Model num_classes {teacher_nc}",
                map.len()
            );
            if !student_classes.is_empty() {
                for (t_idx, slot) in map.iter().enumerate() {
                    if let Some(s_id) = *slot {
                        ensure_omni!(
                            (s_id as usize) < student_classes.len(),
                            "FrozenVisionTeacher: class_map[{t_idx}] = Some({s_id}) out of range for student_classes len {}",
                            student_classes.len()
                        );
                    }
                }
            }
            map.clone()
        } else {
            if !student_classes.is_empty() {
                ensure_omni!(
                    teacher_nc == student_classes.len(),
                    "FrozenVisionTeacher: teacher num_classes ({teacher_nc}) != student_classes len ({}); provide explicit VisionTeacherConfig::class_map to remap",
                    student_classes.len()
                );
                if !effective_teacher_classes.is_empty() {
                    ensure_omni!(
                        effective_teacher_classes.as_slice() == student_classes,
                        "FrozenVisionTeacher: teacher_classes {effective_teacher_classes:?} do not match student_classes {student_classes:?}; provide explicit VisionTeacherConfig::class_map to remap"
                    );
                }
            }
            (0..teacher_nc as u32).map(Some).collect()
        };

        let frozen_model = clone_isolated_frozen_v2(&model, dev, dt)?;

        Ok(Self {
            model: frozen_model,
            teacher_classes: effective_teacher_classes,
            student_classes: student_classes.to_vec(),
            resolved_class_map,
            config: cfg,
        })
    }

    /// Read-only architecture configuration of the frozen [`FoloV2Model`].
    pub fn model_config(&self) -> &FoloV2Config {
        self.model.config()
    }

    /// Active evaluation head mode (`O2m` or `O2o`) of the frozen teacher.
    pub fn head_mode(&self) -> HeadMode {
        self.model.head_mode()
    }

    /// Whether the frozen teacher has fused Conv+BN / `WS-QARepConv3x3` layers.
    pub fn is_fused(&self) -> bool {
        self.model.is_fused()
    }

    /// Whether the internal frozen teacher is in training mode (always `false`).
    pub fn is_training(&self) -> bool {
        self.model.is_training()
    }

    /// Whether any internal teacher parameter has `requires_grad == true` (always `false`).
    pub fn any_requires_grad(&self) -> bool {
        self.model.parameters().iter().any(Tensor::requires_grad)
    }

    /// Deterministic 64-bit FNV-1a fingerprint covering the teacher's architecture config,
    /// active head mode, fused state, dtype, class order/mapping, and every parameter & buffer
    /// tensor value (used to enforce bit-exact teacher identity on checkpoint resume).
    pub fn fingerprint(&self) -> Result<u64> {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x1000_0000_01b3);
            }
        };
        let cfg_json = serde_json::to_string(self.model.config())
            .map_err(|e| OmniError::Invalid(format!("serialising FoloV2Config: {e}")))?;
        mix(&mut h, cfg_json.as_bytes());
        mix(
            &mut h,
            &[match self.model.head_mode() {
                HeadMode::O2m => 1,
                HeadMode::O2o => 2,
            }],
        );
        mix(&mut h, &[u8::from(self.model.is_fused())]);
        mix(
            &mut h,
            &[match self.model.dtype() {
                DType::F32 => 1,
                DType::F16 => 2,
                _ => 0,
            }],
        );
        for list in [&self.teacher_classes, &self.student_classes] {
            mix(&mut h, &(list.len() as u64).to_le_bytes());
            for name in list {
                mix(&mut h, &(name.len() as u64).to_le_bytes());
                mix(&mut h, name.as_bytes());
            }
        }
        mix(&mut h, &(self.resolved_class_map.len() as u64).to_le_bytes());
        for slot in &self.resolved_class_map {
            match slot {
                Some(id) => {
                    mix(&mut h, &[1]);
                    mix(&mut h, &id.to_le_bytes());
                }
                None => mix(&mut h, &[0]),
            }
        }
        let _ng = no_grad();
        with_autocast(false, || -> Result<()> {
            for nt in self.model.named_tensors() {
                mix(&mut h, &(nt.name.len() as u64).to_le_bytes());
                mix(&mut h, nt.name.as_bytes());
                mix(&mut h, &(nt.tensor.dims().len() as u64).to_le_bytes());
                for &d in nt.tensor.dims() {
                    mix(&mut h, &(d as u64).to_le_bytes());
                }
                let cpu = if nt.tensor.device().is_cpu() {
                    nt.tensor.detach()
                } else {
                    nt.tensor.detach().to_device(Device::Cpu)?
                };
                if cpu.dtype().is_float() {
                    let f32_t = if cpu.dtype() == DType::F32 { cpu } else { cpu.to_dtype(DType::F32)? };
                    for v in f32_t.to_vec::<f32>()? {
                        mix(&mut h, &v.to_bits().to_le_bytes());
                    }
                } else if cpu.dtype() == DType::I64 {
                    for v in cpu.to_vec::<i64>()? {
                        mix(&mut h, &v.to_le_bytes());
                    }
                } else if cpu.dtype() == DType::U32 {
                    for v in cpu.to_vec::<u32>()? {
                        mix(&mut h, &v.to_le_bytes());
                    }
                } else if cpu.dtype() == DType::U8 {
                    mix(&mut h, &cpu.to_vec::<u8>()?);
                }
            }
            Ok(())
        })?;
        Ok(h)
    }

    /// Borrow the teacher's [`VisionTeacherConfig`].
    pub fn config(&self) -> &VisionTeacherConfig {
        &self.config
    }

    /// Teacher semantic class names supplied at construction (may be empty if anonymous).
    pub fn teacher_classes(&self) -> &[String] {
        &self.teacher_classes
    }

    /// Student semantic class names supplied at construction (may be empty if anonymous).
    pub fn student_classes(&self) -> &[String] {
        &self.student_classes
    }

    /// Resolved deterministic mapping from teacher class index to optional student class index.
    pub fn resolved_class_map(&self) -> &[Option<u32>] {
        &self.resolved_class_map
    }

    /// Device holding the frozen teacher weights.
    pub fn device(&self) -> Device {
        self.model.device()
    }

    /// Floating dtype of the frozen teacher weights.
    pub fn dtype(&self) -> DType {
        self.model.dtype()
    }

    /// Validate that this teacher's class mapping and class names are compatible with `student_cfg`.
    pub fn validate_for_student(&self, student_cfg: &OmniModelConfig) -> Result<()> {
        self.validate_for_student_classes(student_cfg, None)
    }

    /// Validate that this teacher's class mapping and class names match both `student_cfg` and any
    /// available dataset sidecar class order (`dataset_classes`, used even when
    /// `student_cfg.class_names` is empty so inverted class orders are never silently mixed).
    pub fn validate_for_student_classes(
        &self,
        student_cfg: &OmniModelConfig,
        dataset_classes: Option<&[String]>,
    ) -> Result<()> {
        ensure_omni!(
            !student_cfg.latent_space && student_cfg.latent_channels == 3,
            "FrozenVisionTeacher requires pixel-space 3-channel RGB student frames (got latent_space={}, latent_channels={})",
            student_cfg.latent_space,
            student_cfg.latent_channels
        );
        self.validate_student_nc(student_cfg.num_classes)?;
        let effective_classes: Option<&[String]> = if !student_cfg.class_names.is_empty() {
            if let Some(ds_cls) = dataset_classes
                && !ds_cls.is_empty()
            {
                ensure_omni!(
                    student_cfg.class_names.as_slice() == ds_cls,
                    "FrozenVisionTeacher: student model class_names {:?} do not match dataset box classes {ds_cls:?}",
                    student_cfg.class_names
                );
            }
            Some(student_cfg.class_names.as_slice())
        } else {
            dataset_classes.filter(|ds| !ds.is_empty())
        };
        if let Some(expected_classes) = effective_classes {
            ensure_omni!(
                expected_classes.len() == student_cfg.num_classes,
                "FrozenVisionTeacher: effective student classes len {} != student num_classes {}",
                expected_classes.len(),
                student_cfg.num_classes
            );
            if !self.student_classes.is_empty() {
                ensure_omni!(
                    self.student_classes.as_slice() == expected_classes,
                    "FrozenVisionTeacher: teacher student_classes {:?} do not match effective student classes {expected_classes:?}",
                    self.student_classes
                );
            } else if self.config.class_map.is_none() && !self.teacher_classes.is_empty() {
                ensure_omni!(
                    self.teacher_classes.as_slice() == expected_classes,
                    "FrozenVisionTeacher: teacher_classes {:?} do not match effective student classes {expected_classes:?}; provide explicit VisionTeacherConfig::class_map to remap",
                    self.teacher_classes
                );
            }
        }
        Ok(())
    }

    fn validate_student_nc(&self, student_nc: usize) -> Result<()> {
        ensure_omni!(student_nc >= 1, "FrozenVisionTeacher: student_nc must be >= 1");
        if !self.student_classes.is_empty() {
            ensure_omni!(
                student_nc == self.student_classes.len(),
                "FrozenVisionTeacher: student_nc ({student_nc}) != student_classes len ({})",
                self.student_classes.len()
            );
        }
        if self.config.class_map.is_none() {
            ensure_omni!(
                self.model.config().num_classes == student_nc,
                "FrozenVisionTeacher: teacher num_classes ({}) != student_nc ({student_nc}); provide explicit VisionTeacherConfig::class_map to remap",
                self.model.config().num_classes
            );
        }
        for (t_idx, slot) in self.resolved_class_map.iter().enumerate() {
            if let Some(s_id) = *slot {
                ensure_omni!(
                    (s_id as usize) < student_nc,
                    "FrozenVisionTeacher: resolved class_map[{t_idx}] = Some({s_id}) out of range for student_nc={student_nc}"
                );
            }
        }
        Ok(())
    }

    /// Generate deterministic normalized [`FrameBox`] pseudo-labels for a batch of `[-1, 1]`
    /// `[B, 3, H, W]` RGB Omni frames under `no_grad()` + `with_autocast(false)`.
    pub fn pseudo_label_batch(&self, frames_neg1: &Tensor, student_nc: usize) -> Result<Vec<Vec<FrameBox>>> {
        self.validate_student_nc(student_nc)?;
        let (b, c, h, w) = frames_neg1.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "FrozenVisionTeacher::pseudo_label_batch: expected 4-D [B, 3, H, W], got {:?}",
                frames_neg1.dims()
            ))
        })?;
        ensure_omni!(c == 3, "FrozenVisionTeacher::pseudo_label_batch: expected 3 RGB channels, got {c}");
        ensure_omni!(
            frames_neg1.dtype().is_float(),
            "FrozenVisionTeacher::pseudo_label_batch: expected floating-point [-1, 1] RGB tensor, got {:?}",
            frames_neg1.dtype()
        );
        let max_stride = self.model.strides()[2] as usize;
        ensure_omni!(
            b > 0 && h > 0 && w > 0 && h.is_multiple_of(max_stride) && w.is_multiple_of(max_stride),
            "FrozenVisionTeacher::pseudo_label_batch: shape [{b}, 3, {h}, {w}] must be non-empty with H, W multiples of {max_stride}"
        );
        ensure_omni!(
            frames_neg1.device() == self.model.device(),
            "FrozenVisionTeacher::pseudo_label_batch: input device ({:?}) != teacher device ({:?})",
            frames_neg1.device(),
            self.model.device()
        );

        let _ng = no_grad();
        self.model.eval();
        let dets_batch = with_autocast(false, || -> Result<Vec<Vec<Detection>>> {
            let f32_neg1 = if frames_neg1.dtype() == DType::F32 {
                frames_neg1.detach()
            } else {
                frames_neg1.detach().to_dtype(DType::F32)?
            };
            // Convert Omni [-1, 1] RGB frames to [0, 1] expected by `FoloV2Model::forward`.
            let rgb01 = f32_neg1.add_scalar(1.0)?.mul_scalar(0.5)?.clamp(0.0, 1.0)?;
            let teacher_in =
                if self.model.dtype() == DType::F32 { rgb01 } else { rgb01.to_dtype(self.model.dtype())? };
            let head = self.model.forward(&teacher_in)?;
            let kept_classes: Vec<u32> = self
                .resolved_class_map
                .iter()
                .enumerate()
                .filter_map(|(idx, slot)| slot.map(|_| idx as u32))
                .collect();
            let class_filter = (kept_classes.len() < self.resolved_class_map.len()).then_some(kept_classes);
            // Oversample candidates before `min_box_side_norm` filtering so tiny boxes cannot starve
            // valid boxes when `max_detections` is small; final canonical truncation enforces
            // `self.config.max_detections` strictly after filtering.
            let pre_filter_max_det = if self.config.min_box_side_norm > 0.0 {
                self.config.max_detections.saturating_mul(4).max(300)
            } else {
                self.config.max_detections
            };
            let nms = NmsConfig {
                conf: self.config.conf_threshold,
                iou: self.config.nms_iou,
                max_det: pre_filter_max_det,
                classes: class_filter,
                ..NmsConfig::default()
            };
            let iou_alpha = if self.model.config().iou_head { self.config.iou_alpha } else { 0.0 };
            Ok(head.detections(&nms, iou_alpha)?)
        })?;

        Ok(dets_batch
            .iter()
            .map(|dets| {
                detections_to_frame_boxes(
                    dets,
                    w,
                    h,
                    &self.resolved_class_map,
                    self.config.min_box_side_norm,
                    self.config.max_detections,
                )
            })
            .collect())
    }

    /// Label the missing rows in a single forward pass. In a BPTT chain the
    /// previous target already supplies the current frame and its provenance.
    pub(super) fn resolve_step_boxes(
        &self,
        step: &mut super::batch::UnpackedOmniStep,
        cfg: &OmniModelConfig,
        carried: Option<SlotLabels>,
    ) -> Result<u64> {
        let current_frame =
            if carried.is_none() { Some(step.ctx.narrow(1, 3 * (cfg.context_len - 1), 3)?) } else { None };
        let b = step.x1.dims4()?.0;
        let device = step.x1.device();
        let current = if let Some(labels) = carried {
            step.current = labels;
            Vec::new()
        } else {
            step.current.plan(b, self.config.override_ground_truth)?
        };
        let next = step.next.plan(b, self.config.override_ground_truth)?;
        if current.is_empty() && next.is_empty() {
            return Ok(0);
        }

        let _ng = no_grad();
        let predictions = with_autocast(false, || -> Result<BatchFrameBoxes> {
            let gather = |frames: &Tensor, indices: &[u32]| -> Result<Tensor> {
                if indices.len() == b {
                    return Ok(frames.clone());
                }
                let index = super::batch::u32_idx_on(indices, device)?;
                Ok(frames.index_select(0, &index)?)
            };
            let images = if current.is_empty() {
                gather(&step.x1, &next)?
            } else {
                let cur = gather(current_frame.as_ref().expect("uncached current frame"), &current)?;
                if next.is_empty() { cur } else { Tensor::cat(&[cur, gather(&step.x1, &next)?], 0)? }
            };
            self.pseudo_label_batch(&images, cfg.num_classes)
        })?;
        let mut predictions = predictions.into_iter();
        let mut generated = 0;
        for (slot, missing) in [(&mut step.current, current), (&mut step.next, next)] {
            for row in missing {
                let boxes = predictions.next().expect("one prediction per missing row");
                generated += boxes.len() as u64;
                slot.boxes.as_mut().expect("planned slot")[row as usize] = boxes;
            }
        }
        Ok(generated)
    }
}

fn clone_isolated_frozen_v2(src: &FoloV2Model, dev: Device, dt: DType) -> Result<FoloV2Model> {
    let mut dst = FoloV2Model::with_rng(src.config().clone(), &mut Rng::seed(0))?;
    dst.set_classes(src.classes().to_vec())?;
    dst.set_imgsz(src.imgsz());
    dst.set_head_mode(src.head_mode())?;
    if src.is_fused() {
        dst.fuse()?;
    }
    if dev != dst.device() {
        dst.to_device(dev)?;
    }
    if dt != dst.dtype() {
        dst.to_dtype(dt)?;
    }
    {
        let _ng = no_grad();
        let src_ts = src.named_tensors();
        let dst_ts = dst.named_tensors();
        ensure_omni!(
            src_ts.len() == dst_ts.len(),
            "FrozenVisionTeacher: cloned tensor count mismatch ({} vs {})",
            src_ts.len(),
            dst_ts.len()
        );
        for (s, d) in src_ts.iter().zip(&dst_ts) {
            ensure_omni!(
                s.name == d.name,
                "FrozenVisionTeacher: cloned tensor name mismatch (`{}` vs `{}`)",
                s.name,
                d.name
            );
            d.tensor.copy_from(&s.tensor)?;
        }
    }
    if let Some(cal) = src.int8() {
        dst.set_int8(Some(cal.clone()))?;
    }
    dst.eval();
    for p in dst.parameters() {
        p.set_requires_grad(false);
    }
    Ok(dst)
}

impl SlotLabels {
    pub(super) fn ground_truth(boxes: Option<BatchFrameBoxes>) -> Self {
        Self { boxes, pseudo: None }
    }

    fn plan(&mut self, batch: usize, override_gt: bool) -> Result<Vec<u32>> {
        if let Some(existing) = self.boxes.as_ref() {
            ensure_omni!(
                existing.len() == batch,
                "FrozenVisionTeacher: GT box batch len {} != batch size {batch}",
                existing.len()
            );
            if !override_gt {
                let mut missing = Vec::new();
                let mut mask = vec![false; batch];
                for (i, boxes) in existing.iter().enumerate() {
                    if boxes.is_empty() {
                        missing.push(i as u32);
                        mask[i] = true;
                    }
                }
                self.pseudo = (!missing.is_empty()).then_some(mask);
                return Ok(missing);
            }
        }
        self.boxes = Some(vec![Vec::new(); batch]);
        self.pseudo = Some(vec![true; batch]);
        Ok((0..batch as u32).collect())
    }
}

/// Convert pixel-space `Detection`s for one `img_w x img_h` frame into clamped, filtered,
/// class-remapped normalized [`FrameBox`]es sorted by descending score with canonical tie-breaking.
pub(crate) fn detections_to_frame_boxes(
    dets: &[Detection],
    img_w: usize,
    img_h: usize,
    class_map: &[Option<u32>],
    min_box_side_norm: f32,
    max_detections: usize,
) -> Vec<FrameBox> {
    if dets.is_empty() || img_w == 0 || img_h == 0 || max_detections == 0 {
        return Vec::new();
    }
    let (fw, fh) = (img_w as f32, img_h as f32);
    let mut scored: Vec<(f32, FrameBox)> = Vec::with_capacity(dets.len().min(max_detections));
    for d in dets {
        if !d.score.is_finite()
            || !(d.bbox.x1.is_finite()
                && d.bbox.y1.is_finite()
                && d.bbox.x2.is_finite()
                && d.bbox.y2.is_finite())
        {
            continue;
        }
        let Some(student_class) = class_map.get(d.class as usize).copied().flatten() else {
            continue;
        };
        let x1 = d.bbox.x1.clamp(0.0, fw);
        let y1 = d.bbox.y1.clamp(0.0, fh);
        let x2 = d.bbox.x2.clamp(0.0, fw);
        let y2 = d.bbox.y2.clamp(0.0, fh);
        if !(x2 > x1 && y2 > y1) {
            continue;
        }
        let bw = ((x2 - x1) / fw).clamp(0.0, 1.0);
        let bh = ((y2 - y1) / fh).clamp(0.0, 1.0);
        let cx = (((x1 + x2) * 0.5) / fw).clamp(0.0, 1.0);
        let cy = (((y1 + y2) * 0.5) / fh).clamp(0.0, 1.0);
        if !(cx.is_finite() && cy.is_finite() && bw.is_finite() && bh.is_finite()) {
            continue;
        }
        if bw <= 0.0 || bh <= 0.0 || bw < min_box_side_norm || bh < min_box_side_norm {
            continue;
        }
        scored.push((d.score, FrameBox { class_id: student_class, cx, cy, w: bw, h: bh }));
    }

    scored.sort_by(|(sa, a), (sb, b)| {
        sb.total_cmp(sa)
            .then_with(|| a.class_id.cmp(&b.class_id))
            .then_with(|| a.cx.total_cmp(&b.cx))
            .then_with(|| a.cy.total_cmp(&b.cy))
            .then_with(|| a.w.total_cmp(&b.w))
            .then_with(|| a.h.total_cmp(&b.h))
    });
    scored.truncate(max_detections);
    scored.into_iter().map(|(_, fb)| fb).collect()
}

#[cfg(test)]
mod tests {
    use folo_vision::boxes::Xyxy;

    use super::*;

    #[test]
    fn detections_to_frame_boxes_converts_filters_remaps_and_sorts_canonically() {
        let dets = vec![
            // Overshooting corners clamped cleanly to [0, 64] x [0, 32].
            Detection { bbox: Xyxy::new(-8.0, 8.0, 32.0, 40.0), score: 0.8, class: 1 },
            // Same score tie-broken by mapped class_id, then geometry.
            Detection { bbox: Xyxy::new(16.0, 8.0, 48.0, 24.0), score: 0.8, class: 0 },
            // Dropped because teacher class 2 maps to None.
            Detection { bbox: Xyxy::new(0.0, 0.0, 32.0, 32.0), score: 0.99, class: 2 },
            // Dropped because width 1 / 64 = 0.015625 < min_box_side_norm (0.05).
            Detection { bbox: Xyxy::new(10.0, 0.0, 11.0, 16.0), score: 0.95, class: 0 },
            // Dropped because non-finite coordinate or score.
            Detection { bbox: Xyxy::new(f32::NAN, 0.0, 20.0, 20.0), score: 0.95, class: 0 },
            Detection { bbox: Xyxy::new(0.0, 0.0, 20.0, 20.0), score: f32::INFINITY, class: 0 },
            // Dropped because inverted corners.
            Detection { bbox: Xyxy::new(20.0, 20.0, 10.0, 10.0), score: 0.95, class: 0 },
            // Higher score wins first slot.
            Detection { bbox: Xyxy::new(32.0, 0.0, 64.0, 16.0), score: 0.9, class: 1 },
        ];
        // Teacher class 0 -> student 1, teacher class 1 -> student 0, teacher class 2 -> None.
        let cmap = [Some(1), Some(0), None];
        let boxes = detections_to_frame_boxes(&dets, 64, 32, &cmap, 0.05, 10);
        assert_eq!(boxes.len(), 3);

        // Slot 0: score 0.9, teacher class 1 -> student class 0, [32..64]x[0..16] on 64x32 -> cx=0.75, cy=0.25, w=0.5, h=0.5
        assert_eq!(boxes[0].class_id, 0);
        assert!((boxes[0].cx - 0.75).abs() < 1e-6 && (boxes[0].cy - 0.25).abs() < 1e-6);
        assert!((boxes[0].w - 0.5).abs() < 1e-6 && (boxes[0].h - 0.5).abs() < 1e-6);

        // Slot 1: score 0.8, teacher class 1 -> student class 0 (beats student class 1 on tie-break), clamped [0..32]x[8..32]
        assert_eq!(boxes[1].class_id, 0);
        assert!((boxes[1].cx - 0.25).abs() < 1e-6 && (boxes[1].cy - 0.625).abs() < 1e-6);
        assert!((boxes[1].w - 0.5).abs() < 1e-6 && (boxes[1].h - 0.75).abs() < 1e-6);

        // Slot 2: score 0.8, teacher class 0 -> student class 1, [16..48]x[8..24] -> cx=0.5, cy=0.5, w=0.5, h=0.5
        assert_eq!(boxes[2].class_id, 1);
        assert!((boxes[2].cx - 0.5).abs() < 1e-6 && (boxes[2].cy - 0.5).abs() < 1e-6);
        assert!((boxes[2].w - 0.5).abs() < 1e-6 && (boxes[2].h - 0.5).abs() < 1e-6);
    }
}
