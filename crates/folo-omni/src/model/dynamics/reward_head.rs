//! Object-grounded multi-scale symlog reward & 2-class termination (`done`) head
//! ([`OmniRewardDoneHead`]) attached to [`super::OmniDynamicsCore`].

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_nn::{Forward, Linear, Module};

use super::super::ops::{match_dtype, spatial_max_safe};
use crate::error::{OmniError, Result, ensure_omni};

/// Multi-scale symlog reward and 2-class termination (`done`) head tapping `mid.res1`,
/// full-resolution decoder output `out_feat`, `cond`, and optional object-grounded
/// `[GAP(s3), GMP(s3), GAP(|delta_n3|)]` features.
pub struct OmniRewardDoneHead {
    /// Hidden fusion projection -> `cond_dim`.
    pub fc1: Linear,
    /// Scalar symlog reward projection `Linear(cond_dim -> 1)`.
    pub reward_out: Linear,
    /// 2-class termination logits `Linear(cond_dim -> 2)` (`[running, done]`).
    pub done_out: Linear,
    object_grounded: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum ObjGrounding<'a> {
    Raw(&'a Tensor, &'a Tensor),
    Pooled(&'a Tensor),
}

impl OmniRewardDoneHead {
    /// Construct an [`OmniRewardDoneHead`].
    pub fn new(
        mid_dim: usize,
        out_dim: usize,
        cond_dim: usize,
        num_classes: usize,
        neck_c3: usize,
        object_grounded: bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        ensure_omni!(
            mid_dim > 0 && out_dim > 0 && cond_dim > 0,
            "OmniRewardDoneHead: mid_dim ({mid_dim}), out_dim ({out_dim}), cond_dim ({cond_dim}) must be > 0"
        );
        let extra_obj = if object_grounded { 2 * num_classes + neck_c3 } else { 0 };
        let in_dim = 2 * mid_dim + 2 * out_dim + cond_dim + extra_obj;
        Ok(Self {
            fc1: Linear::new(in_dim, cond_dim, true, rng),
            reward_out: Linear::new(cond_dim, 1, true, rng),
            done_out: Linear::new(cond_dim, 2, true, rng),
            object_grounded,
        })
    }

    /// Predict `(reward_symlog [B, 1], done_logits [B, 2])`.
    pub fn forward(
        &self,
        mid_feat: &Tensor,
        out_feat: &Tensor,
        cond: &Tensor,
        obj_grounding: Option<(&Tensor, &Tensor)>,
    ) -> Result<(Tensor, Tensor)> {
        self.forward_with_grounding(
            mid_feat,
            out_feat,
            cond,
            obj_grounding.map(|(s3, dn3)| ObjGrounding::Raw(s3, dn3)),
        )
    }

    pub(crate) fn forward_with_grounding(
        &self,
        mid_feat: &Tensor,
        out_feat: &Tensor,
        cond: &Tensor,
        obj_grounding: Option<ObjGrounding<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        let mid_mean = mid_feat.mean([2, 3], false)?;
        let dt = mid_mean.dtype();
        let mid_max = spatial_max_safe(mid_feat, dt)?;
        let out_mean = match_dtype(&out_feat.mean([2, 3], false)?, dt)?;
        let out_max = spatial_max_safe(out_feat, dt)?;
        let cond_t = match_dtype(cond, dt)?;
        let cat = if self.object_grounded {
            match obj_grounding.ok_or_else(|| {
                OmniError::Invalid(
                    "OmniRewardDoneHead: object-grounded head requires (s3, delta_n3) context".into(),
                )
            })? {
                ObjGrounding::Raw(s3, delta_n3) => Tensor::cat(
                    &[
                        mid_mean,
                        mid_max,
                        out_mean,
                        out_max,
                        cond_t,
                        match_dtype(&s3.mean([2, 3], false)?, dt)?,
                        spatial_max_safe(s3, dt)?,
                        match_dtype(&delta_n3.abs()?.mean([2, 3], false)?, dt)?,
                    ],
                    1,
                )?,
                ObjGrounding::Pooled(pooled) => {
                    Tensor::cat(&[mid_mean, mid_max, out_mean, out_max, cond_t, match_dtype(pooled, dt)?], 1)?
                }
            }
        } else {
            Tensor::cat(&[mid_mean, mid_max, out_mean, out_max, cond_t], 1)?
        };
        let h = self.fc1.forward(&cat)?.gelu()?;
        Ok((self.reward_out.forward(&h)?, self.done_out.forward(&h)?))
    }
}

impl Module for OmniRewardDoneHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("fc1", &self.fc1);
        f("reward_out", &self.reward_out);
        f("done_out", &self.done_out);
    }
}
