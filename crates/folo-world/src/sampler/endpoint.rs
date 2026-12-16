//! Values on one completed ODE trajectory before applying output constraints.

use folo_core::{DType, Tensor};

use super::{SampleConfig, SampleOutput};
use crate::error::{Result, WorldError};

/// Raw result of one trajectory. Its memory belongs to the next environment
/// step. The other trajectory in an antithetic pair reads the same old memory.
pub struct OdeEndpoint {
    /// State at flow time one, before clamping, color feedback or decoding.
    pub raw_frame: Tensor,
    /// Final conditioned symlog reward, if present.
    pub reward: Option<Tensor>,
    /// Final conditioned done logits, if present.
    pub done_logits: Option<Tensor>,
    /// Next spatial memory, if the dynamics are recurrent.
    pub memory: Option<Tensor>,
}

/// Average matching outputs of two trajectories on their original device.
/// Reject broadcasting across samples. Halve large F32 terms before adding to avoid
/// overflow. Add smaller terms first to avoid losing subnormal contributions.
/// Perform the addition of two F16 terms in F32.
pub fn trajectory_midpoint(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.dims() != b.dims() || a.dtype() != b.dtype() || a.device() != b.device() {
        return Err(WorldError::Invalid(
            "antithetic trajectories disagree on tensor shape, type or device".into(),
        ));
    }
    if a.device().is_gpu()
        && let Some(average) = folo_gpu::try_forecast_midpoint(a, b)?
    {
        return Ok(average);
    }
    match a.dtype() {
        DType::F32 => {
            let large = a.abs()?.maximum(&b.abs()?)?.gt_scalar(f32::MAX / 2.)?;
            let scaled = |x: &Tensor| large.where_cond(&x.mul_scalar(0.5)?, x);
            let sum = scaled(a)?.add(&scaled(b)?)?;
            Ok(large.where_cond(&sum, &sum.mul_scalar(0.5)?)?)
        }
        DType::F16 => Ok(a
            .to_dtype(DType::F32)?
            .add(&b.to_dtype(DType::F32)?)?
            .mul_scalar(0.5)?
            .to_dtype(DType::F16)?),
        _ => Err(WorldError::Invalid("antithetic trajectories require floating-point outputs".into())),
    }
}

impl OdeEndpoint {
    /// Average before converting rewards, applying softmax or advancing memory.
    pub fn midpoint(self, other: Self) -> Result<Self> {
        fn pair(a: Option<Tensor>, b: Option<Tensor>) -> Result<Option<Tensor>> {
            match (a, b) {
                (None, None) => Ok(None),
                (Some(a), Some(b)) => Ok(Some(trajectory_midpoint(&a, &b)?)),
                _ => {
                    Err(WorldError::Invalid("antithetic trajectories returned different output heads".into()))
                }
            }
        }
        Ok(Self {
            raw_frame: trajectory_midpoint(&self.raw_frame, &other.raw_frame)?,
            reward: pair(self.reward, other.reward)?,
            done_logits: pair(self.done_logits, other.done_logits)?,
            memory: pair(self.memory, other.memory)?,
        })
    }

    /// Apply the output constraints once to the selected endpoint.
    pub fn finish(self, cfg: &SampleConfig, context: &Tensor, pixel_identity: bool) -> Result<SampleOutput> {
        let (frame, raw_frame) = cfg.finish_frame(self.raw_frame, context, pixel_identity)?;
        Ok(SampleOutput {
            frame,
            raw_frame,
            reward: self.reward,
            done_logits: self.done_logits,
            memory: self.memory,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_preserves_finite_extremes_and_rejects_broadcast() -> Result<()> {
        let a = Tensor::from_vec(vec![f32::MAX, -f32::MAX], [2])?;
        let b = Tensor::from_vec(vec![f32::MAX, f32::MAX], [2])?;
        assert_eq!(trajectory_midpoint(&a, &b)?.to_vec::<f32>()?, vec![f32::MAX, 0.]);
        let tiny = f32::from_bits(1);
        let x = [tiny, -tiny, 3. * tiny, f32::MAX, -f32::MAX, f32::MAX / 2.];
        let y = [tiny, -tiny, tiny, tiny, -f32::MAX, f32::MAX / 2.];
        let lhs = Tensor::from_vec(x.to_vec(), [6])?;
        let rhs = Tensor::from_vec(y.to_vec(), [6])?;
        let expected: Vec<_> = x.into_iter().zip(y).map(|(u, v)| u.midpoint(v)).collect();
        assert_eq!(trajectory_midpoint(&lhs, &rhs)?.to_vec::<f32>()?, expected);
        let h = Tensor::from_vec(vec![65504., 2f32.powi(-24)], [2])?.to_dtype(DType::F16)?;
        assert_eq!(
            trajectory_midpoint(&h, &h)?.to_dtype(DType::F32)?.to_vec::<f32>()?,
            vec![65504., 2f32.powi(-24)]
        );
        assert!(trajectory_midpoint(&a, &h).is_err());
        assert!(trajectory_midpoint(&a, &a.narrow(0, 0, 1)?).is_err());
        Ok(())
    }
}
