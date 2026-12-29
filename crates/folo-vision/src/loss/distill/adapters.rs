//! Training-only `1×1` linear projection adapters ([`DistillAdapters`]) for CWD neck feature
//! distillation, CrossKD (`folo2-*` teacher with `folo-*` or `folo2-*` student), and VFM P5/P4/P3 KD (`docs/MODEL.md` §8.9).
//!
//! All adapter tensors live under the `distill_adapter.*` namespace ([`folo_nn::io::Namespace::DistillAdapter`]),
//! so checkpoints persist adapter weights and optimizer state bit-exactly for `--resume` while
//! [`folo_nn::ModelEma`] and exported inference `.folo` weights never include them.

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_nn::{Conv2d, Conv2dConfig, Error, Forward, Module, Result, init};

use crate::model::v2::CrossKdFeatures;

/// Deterministic RNG mixer for training-only distillation adapters so enabling adapters never perturbs
/// the student detector's own weight initialization stream.
const ADAPTER_SEED_SALT: u64 = 0x4449_5354_4144_4150; // "DISTADAP"

fn make_adapter_conv(c_in: usize, c_out: usize, rng: &mut Rng) -> Result<Conv2d> {
    let conv = Conv2d::try_new(Conv2dConfig::new(c_in, c_out, 1), rng)?;
    if let Some(bias) = &conv.bias {
        init::constant_(bias, 0.0)?;
    }
    if c_in == c_out {
        let mut eye = vec![0.0f32; c_out * c_in];
        for i in 0..c_in {
            eye[i * c_in + i] = 1.0;
        }
        let _g = no_grad();
        let eye_t = Tensor::from_vec(eye, [c_out, c_in, 1, 1])?;
        conv.weight.copy_from(&eye_t)?;
    }
    Ok(conv)
}

pub(super) fn forward_adapter_conv(conv: &Conv2d, x: &Tensor) -> Result<Tensor> {
    if x.dtype() != conv.weight.dtype() && folo_core::autocast_dtype().is_none() {
        conv.forward(&x.to_dtype(conv.weight.dtype())?)
    } else {
        conv.forward(x)
    }
}

fn make_adapter_triple(c_in: [usize; 3], c_out: [usize; 3], rng: &mut Rng) -> Result<[Conv2d; 3]> {
    Ok([
        make_adapter_conv(c_in[0], c_out[0], rng)?,
        make_adapter_conv(c_in[1], c_out[1], rng)?,
        make_adapter_conv(c_in[2], c_out[2], rng)?,
    ])
}

fn forward_triple(convs: &[Conv2d; 3], feats: &[Tensor; 3]) -> Result<[Tensor; 3]> {
    Ok([
        forward_adapter_conv(&convs[0], &feats[0])?,
        forward_adapter_conv(&convs[1], &feats[1])?,
        forward_adapter_conv(&convs[2], &feats[2])?,
    ])
}

/// Training-only `1×1` Conv2d channel projection adapters for CWD neck distillation, cross-scale
/// FOLO v2 CrossKD, and precomputed VFM P5/P4/P3 dense feature distillation.
///
/// Tensor names follow `distill_adapter.{cwd,cross_box,cross_cls}.{p3,p4,p5}.{weight,bias}`,
/// `distill_adapter.vfm_p5.{weight,bias}`, `distill_adapter.vfm_p4.{weight,bias}`, and `distill_adapter.vfm_p3.{weight,bias}`.
pub struct DistillAdapters {
    /// Per-level `[P3, P4, P5]` `1×1` Conv2d projections `C_s[l] -> C_t[l]` for CWD neck features.
    pub cwd: Option<[Conv2d; 3]>,
    /// Per-level `[P3, P4, P5]` `1×1` Conv2d projections `c_box_s -> c_box_t` for cross-scale CrossKD.
    pub cross_box: Option<[Conv2d; 3]>,
    /// Per-level `[P3, P4, P5]` `1×1` Conv2d projections `c_cls_s -> c_cls_t` for cross-scale CrossKD.
    pub cross_cls: Option<[Conv2d; 3]>,
    /// Optional `1×1` Conv2d projection `C_P5_student -> C_vfm` for precomputed VFM P5 distillation.
    pub vfm_p5: Option<Conv2d>,
    /// Optional `1×1` Conv2d projection `C_P4_student -> C_vfm` for precomputed VFM P4 distillation.
    pub vfm_p4: Option<Conv2d>,
    /// Optional training-only P3 projection from student channels to VFM channels.
    pub vfm_p3: Option<Conv2d>,
}

impl DistillAdapters {
    /// Construct the required training-only adapters from optional CWD `(student_neck_ch, teacher_neck_ch)`
    /// and optional CrossKD `((student_c_box, student_c_cls), (teacher_c_box, teacher_c_cls))`.
    ///
    /// When `cross_kd_widths` has matching `(c_box, c_cls)`, `cross_box` and `cross_cls` stay `None`
    /// (preserving the zero-adapter fast path).
    pub fn new(
        cwd_channels: Option<([usize; 3], [usize; 3])>,
        cross_kd_widths: Option<((usize, usize), (usize, usize))>,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::new_with_vfm_scales(cwd_channels, cross_kd_widths, None, None, rng)
    }

    /// Like [`Self::new`], also attaching `vfm_p5` (`C_P5_student -> C_vfm`) when `vfm_channels` is `Some`.
    pub fn new_with_vfm(
        cwd_channels: Option<([usize; 3], [usize; 3])>,
        cross_kd_widths: Option<((usize, usize), (usize, usize))>,
        vfm_channels: Option<(usize, usize)>,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::new_with_vfm_scales(cwd_channels, cross_kd_widths, vfm_channels, None, rng)
    }

    /// Like [`Self::new`], attaching optional `vfm_p5` (`C_P5 -> C_vfm`) and/or `vfm_p4` (`C_P4 -> C_vfm`).
    ///
    /// Draws `vfm_p4` after `vfm_p5` so runs with `vfm_p4 == None` keep bit-identical initialization.
    pub fn new_with_vfm_scales(
        cwd_channels: Option<([usize; 3], [usize; 3])>,
        cross_kd_widths: Option<((usize, usize), (usize, usize))>,
        vfm_p5_channels: Option<(usize, usize)>,
        vfm_p4_channels: Option<(usize, usize)>,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::new_with_vfm_pyramid(
            cwd_channels,
            cross_kd_widths,
            [None, vfm_p4_channels, vfm_p5_channels],
            rng,
        )
    }

    fn new_with_vfm_pyramid(
        cwd_channels: Option<([usize; 3], [usize; 3])>,
        cross_kd_widths: Option<((usize, usize), (usize, usize))>,
        [p3, p4, p5]: [Option<(usize, usize)>; 3],
        rng: &mut Rng,
    ) -> Result<Self> {
        let cwd = cwd_channels.map(|(s, t)| make_adapter_triple(s, t, rng)).transpose()?;
        let (cross_box, cross_cls) = match cross_kd_widths {
            Some(((sb, sc), (tb, tc))) if sb != tb || sc != tc => (
                Some(make_adapter_triple([sb; 3], [tb; 3], rng)?),
                Some(make_adapter_triple([sc; 3], [tc; 3], rng)?),
            ),
            _ => (None, None),
        };
        // Keep the P5 and P4 initialization streams unchanged when P3 is enabled.
        let mut make = |channels: Option<(usize, usize)>| {
            channels.map(|(s, v)| make_adapter_conv(s, v, rng)).transpose()
        };
        Ok(Self { cwd, cross_box, cross_cls, vfm_p5: make(p5)?, vfm_p4: make(p4)?, vfm_p3: make(p3)? })
    }

    /// Build [`DistillAdapters`] deterministically from a run's `seed` (without touching the student
    /// model's own RNG), returning `Ok(None)` when neither CWD nor cross-scale CrossKD adapters are needed.
    pub fn from_seed(
        cwd_channels: Option<([usize; 3], [usize; 3])>,
        cross_kd_widths: Option<((usize, usize), (usize, usize))>,
        seed: u64,
    ) -> Result<Option<Self>> {
        Self::from_seed_with_vfm_scales(cwd_channels, cross_kd_widths, None, None, seed)
    }

    /// Like [`Self::from_seed`], also attaching `vfm_p5` when `vfm_channels` is `Some((p5_ch, vfm_ch))`.
    pub fn from_seed_with_vfm(
        cwd_channels: Option<([usize; 3], [usize; 3])>,
        cross_kd_widths: Option<((usize, usize), (usize, usize))>,
        vfm_channels: Option<(usize, usize)>,
        seed: u64,
    ) -> Result<Option<Self>> {
        Self::from_seed_with_vfm_scales(cwd_channels, cross_kd_widths, vfm_channels, None, seed)
    }

    /// Like [`Self::from_seed`], attaching optional `vfm_p5` and/or `vfm_p4` VFM projection adapters.
    pub fn from_seed_with_vfm_scales(
        cwd_channels: Option<([usize; 3], [usize; 3])>,
        cross_kd_widths: Option<((usize, usize), (usize, usize))>,
        vfm_p5_channels: Option<(usize, usize)>,
        vfm_p4_channels: Option<(usize, usize)>,
        seed: u64,
    ) -> Result<Option<Self>> {
        Self::from_seed_with_vfm_pyramid(
            cwd_channels,
            cross_kd_widths,
            [None, vfm_p4_channels, vfm_p5_channels],
            seed,
        )
    }

    /// Build optional `(student_channels, bank_channels)` projections in `[P3, P4, P5]` order.
    pub fn from_seed_with_vfm_pyramid(
        cwd_channels: Option<([usize; 3], [usize; 3])>,
        cross_kd_widths: Option<((usize, usize), (usize, usize))>,
        vfm: [Option<(usize, usize)>; 3],
        seed: u64,
    ) -> Result<Option<Self>> {
        let mut rng = Rng::seed(seed ^ ADAPTER_SEED_SALT);
        let ad = Self::new_with_vfm_pyramid(cwd_channels, cross_kd_widths, vfm, &mut rng)?;
        Ok((!ad.is_empty()).then_some(ad))
    }

    /// True when no adapters were constructed.
    pub fn is_empty(&self) -> bool {
        self.cwd.is_none() && self.cross_box.is_none() && self.cross_cls.is_none() && !self.has_vfm()
    }

    /// True when CWD neck feature projection adapters are present.
    pub fn has_cwd(&self) -> bool {
        self.cwd.is_some()
    }

    /// True when cross-scale CrossKD head feature projection adapters are present.
    pub fn has_cross_kd(&self) -> bool {
        self.cross_box.is_some() || self.cross_cls.is_some()
    }

    /// True when the P5 VFM projection adapter is present.
    pub fn has_vfm_p5(&self) -> bool {
        self.vfm_p5.is_some()
    }

    /// True when the P4 VFM projection adapter is present.
    pub fn has_vfm_p4(&self) -> bool {
        self.vfm_p4.is_some()
    }

    /// True when the P3 VFM projection adapter is present.
    pub fn has_vfm_p3(&self) -> bool {
        self.vfm_p3.is_some()
    }

    /// True when any VFM projection adapter is present.
    pub fn has_vfm(&self) -> bool {
        self.has_vfm_p5() || self.has_vfm_p4() || self.has_vfm_p3()
    }

    /// Project student P5 features (`[B, C_P5, H/32, W/32]`) into VFM channel space `[B, C_vfm, H/32, W/32]`.
    pub fn project_vfm_p5(&self, p5: &Tensor) -> Result<Tensor> {
        let Some(conv) = &self.vfm_p5 else {
            return Err(Error::Invalid(
                "DistillAdapters::project_vfm_p5: VFM P5 adapter is not enabled".into(),
            ));
        };
        forward_adapter_conv(conv, p5)
    }

    /// Project student P4 features (`[B, C_P4, H/16, W/16]`) into VFM channel space `[B, C_vfm, H/16, W/16]`.
    pub fn project_vfm_p4(&self, p4: &Tensor) -> Result<Tensor> {
        let Some(conv) = &self.vfm_p4 else {
            return Err(Error::Invalid(
                "DistillAdapters::project_vfm_p4: VFM P4 adapter is not enabled".into(),
            ));
        };
        forward_adapter_conv(conv, p4)
    }

    /// Project student P3 features into the VFM channel space at stride 8.
    pub fn project_vfm_p3(&self, p3: &Tensor) -> Result<Tensor> {
        let Some(conv) = &self.vfm_p3 else {
            return Err(Error::Invalid(
                "DistillAdapters::project_vfm_p3: VFM P3 adapter is not enabled".into(),
            ));
        };
        forward_adapter_conv(conv, p3)
    }

    /// Project student `[P3, P4, P5]` neck features into teacher neck channel widths for [`super::cwd_loss`].
    pub fn project_pyramid(&self, feats: &[Tensor; 3]) -> Result<[Tensor; 3]> {
        let convs = self.cwd.as_ref().ok_or_else(|| {
            Error::Invalid("DistillAdapters::project_pyramid: CWD adapters are not enabled".into())
        })?;
        forward_triple(convs, feats)
    }

    /// Project student [`CrossKdFeatures`] into teacher `(c_box, c_cls)` widths for cross-scale CrossKD.
    pub fn project_cross_features(&self, feats: &CrossKdFeatures) -> Result<CrossKdFeatures> {
        let box_feats = self
            .cross_box
            .as_ref()
            .map_or_else(|| Ok(feats.box_feats.clone()), |c| forward_triple(c, &feats.box_feats))?;
        let cls_feats = self
            .cross_cls
            .as_ref()
            .map_or_else(|| Ok(feats.cls_feats.clone()), |c| forward_triple(c, &feats.cls_feats))?;
        Ok(CrossKdFeatures { box_feats, cls_feats })
    }
}

impl Module for DistillAdapters {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (group, names) in [
            (&self.cwd, ["distill_adapter.cwd.p3", "distill_adapter.cwd.p4", "distill_adapter.cwd.p5"]),
            (
                &self.cross_box,
                [
                    "distill_adapter.cross_box.p3",
                    "distill_adapter.cross_box.p4",
                    "distill_adapter.cross_box.p5",
                ],
            ),
            (
                &self.cross_cls,
                [
                    "distill_adapter.cross_cls.p3",
                    "distill_adapter.cross_cls.p4",
                    "distill_adapter.cross_cls.p5",
                ],
            ),
        ] {
            if let Some(convs) = group {
                for (name, conv) in names.iter().zip(convs) {
                    f(name, conv);
                }
            }
        }
        for (name, conv) in [
            ("distill_adapter.vfm_p5", &self.vfm_p5),
            ("distill_adapter.vfm_p4", &self.vfm_p4),
            ("distill_adapter.vfm_p3", &self.vfm_p3),
        ] {
            if let Some(c) = conv {
                f(name, c);
            }
        }
    }
}
