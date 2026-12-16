//! One local color correction between successive RGB solves. The front end
//! preserves the raw ODE endpoint for diagnostics and the next context takes
//! the corrected frame. Nothing here participates in the ODE stages.

use folo_core::{DType, Tensor};

use super::SampleConfig;
use crate::error::{Result, WorldError};

impl SampleConfig {
    pub(super) fn validate_feedback(&self) -> Result<()> {
        if self.color_feedback && self.motion_feedback {
            return Err(WorldError::Invalid(
                "color_feedback and motion_feedback are mutually exclusive".into(),
            ));
        }
        if self.uses_rgb_feedback() && !self.clamp_output {
            return Err(WorldError::Invalid("RGB feedback requires clamp_output".into()));
        }
        Ok(())
    }

    /// Validate the solver and ensure any RGB feedback is compatible with this codec.
    pub fn validate_for_codec(&self, codec: &dyn crate::SpatialCodec) -> Result<()> {
        self.validate()?;
        if self.uses_rgb_feedback() {
            Self::check_rgb(codec.is_pixel_identity(), codec.latent_channels())?;
        }
        Ok(())
    }

    /// Check sampling compatibility before constructing a trainer or loading a codec.
    pub fn validate_for_model(&self, model: &crate::WorldModelConfig) -> Result<()> {
        self.validate()?;
        if self.uses_rgb_feedback() {
            Self::check_rgb(!model.latent_space, model.latent_channels)?;
        }
        Ok(())
    }

    fn check_rgb(pixel_identity: bool, channels: usize) -> Result<()> {
        if !pixel_identity || channels != 3 {
            return Err(WorldError::Invalid("RGB feedback requires an RGB pixel model".into()));
        }
        Ok(())
    }

    /// Finish a sampled frame, returning `(frame, raw_frame)`. The raw endpoint is
    /// always preserved, even when a non-finite value is hidden by clamping.
    /// Shared by the World and Omni integrators. RGB feedback requires a
    /// clamped RGB pixel codec, and never differentiates through the correction.
    pub fn finish_frame(
        &self,
        raw: Tensor,
        context: &Tensor,
        pixel_identity: bool,
    ) -> Result<(Tensor, Tensor)> {
        self.validate_feedback()?;
        let clamp = self.clamp_output && pixel_identity;
        let frame = if self.uses_rgb_feedback() {
            if !clamp {
                return Err(WorldError::Invalid("RGB feedback requires a clamped RGB pixel model".into()));
            }
            feedback(self.motion_feedback, &raw, context)?
        } else if clamp {
            raw.clamp(-1.0, 1.0)?
        } else {
            raw.clone()
        };
        Ok((frame, raw))
    }
}

fn feedback(motion: bool, raw: &Tensor, context: &Tensor) -> Result<Tensor> {
    if folo_core::is_grad_enabled() && (raw.requires_grad() || context.requires_grad()) {
        return Err(WorldError::Invalid("RGB feedback requires inference without gradients".into()));
    }
    let (b, cc, h, w) = context.dims4()?;
    if b == 0
        || h == 0
        || w == 0
        || cc < 3
        || !cc.is_multiple_of(3)
        || raw.dims() != [b, 3, h, w]
        || context.device() != raw.device()
        || !matches!(raw.dtype(), DType::F32 | DType::F16)
        || context.dtype() != raw.dtype()
    {
        return Err(WorldError::Invalid(
            "RGB feedback expects RGB [B, 3, H, W] and history [B, 3 * L, H, W] on the same device and F32 or F16 dtype".into(),
        ));
    }
    if !raw.device().is_cpu() {
        return Ok(if motion {
            folo_gpu::motion_feedback(raw, context)?
        } else {
            folo_gpu::color_feedback(raw, context)?
        });
    }
    if motion {
        return super::motion::apply(raw, context, [b, cc, h, w]);
    }
    let prev = context.narrow(1, cc - 3, 3)?.to_dtype(DType::F32)?;
    let mut pred = raw.to_dtype(DType::F32)?.to_vec::<f32>()?;
    for value in &mut pred {
        *value = value.clamp(-1., 1.);
    }
    let mut out = vec![0.; pred.len()];
    prev.with_f32_slice(|frames| {
        let len = 3 * h * w;
        for ((dst, cur), hist) in
            out.chunks_exact_mut(len).zip(pred.chunks_exact(len)).zip(frames.chunks_exact(len))
        {
            project(dst, cur, hist, h, w);
        }
    })?;
    Ok(Tensor::from_vec(out, raw.dims())?.to_dtype(raw.dtype())?)
}

type Rgb = [f32; 3];

#[inline]
fn dist(a: Rgb, b: Rgb) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

fn project(out: &mut [f32], cur: &[f32], prev: &[f32], h: usize, w: usize) {
    let n = h * w;
    let read = |img: &[f32], i: usize| [img[i], img[i + n], img[i + n * 2]];
    for i in 0..n {
        let (x, y) = (i % w, i / w);
        let p = read(cur, i);
        // Keep the center on a tie, then the first sample in row order.
        let mut best = read(prev, i);
        let mut d = dist(p, best);
        let mut sum = [0.; 3];
        let (mut spatial, mut motion, mut count) = (0., 0., 0.);
        for row in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for col in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                let j = row * w + col;
                let (q, v) = (read(cur, j), read(prev, j));
                let dv = dist(p, v);
                if dv < d {
                    best = v;
                    d = dv;
                }
                spatial += dist(q, p);
                motion += dist(q, v);
                for k in 0..3 {
                    sum[k] += q[k] - p[k];
                }
                count += 1.;
            }
        }
        // One edge-aware smoothing step, then a compactly supported pull
        // toward a previous color. Fast motion weakens that second step.
        let mut s = p;
        if spatial.is_finite() && motion.is_finite() {
            let a = 0.06f32.powi(2) / (0.06f32.powi(2) + spatial / (3. * count));
            for k in 0..3 {
                s[k] += a * (sum[k] / count);
            }
            let trust = 0.05f32.powi(2) / (0.05f32.powi(2) + motion / (3. * count));
            let support = (1. - dist(s, best) / (3. * 0.12f32.powi(2))).max(0.);
            let gain = trust * support * support;
            for k in 0..3 {
                s[k] += gain * (best[k] - s[k]);
            }
        }
        for k in 0..3 {
            out[i + k * n] = s[k].clamp(-1., 1.);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_core::{no_grad, rng::Rng};

    fn gray(v: &[f32]) -> Tensor {
        Tensor::from_vec(v.repeat(3), [1, 3, 1, v.len()]).unwrap()
    }

    #[test]
    fn spatial_update_is_simultaneous_and_respects_image_edges() -> Result<()> {
        let cfg = SampleConfig::default().with_color_feedback(true);
        // Each pixel has just two neighbors counting itself. E=0.06²/2,
        // so each moves 2/3 of the way toward their common mean. The old
        // color is distant and contributes no temporal correction.
        let (y, raw) = cfg.finish_frame(gray(&[0., 0.06]), &gray(&[1., 1.]), true)?;
        assert_eq!(raw.to_vec::<f32>()?, [0., 0.06].repeat(3));
        for pair in y.to_vec::<f32>()?.as_chunks::<2>().0 {
            assert!((pair[0] - 0.02).abs() < 1e-6 && (pair[1] - 0.04).abs() < 1e-6);
        }
        // A flat new color is unaffected by a distant prior.
        assert_eq!(feedback(false, &gray(&[-0.4]), &gray(&[0.1]))?.to_vec::<f32>()?, [-0.4; 3]);
        Ok(())
    }

    #[test]
    fn color_choice_uses_one_rgb_sample_and_preserves_center_ties() -> Result<()> {
        let old = gray(&[0.04, -0.04, 0.04]);
        let y = feedback(false, &gray(&[0.; 3]), &old)?.to_vec::<f32>()?;
        let expected = 0.04 * (0.0025 / 0.0041) * (1.0f32 - 0.0016 / 0.0144).powi(2);
        for channel in y.as_chunks::<3>().0 {
            assert!((channel[0] - expected).abs() < 1e-6);
            assert!((channel[1] + expected).abs() < 1e-6);
            assert!((channel[2] - expected).abs() < 1e-6);
        }
        // Equal nearby colors differ only in which channel is nonzero.
        // When the center is farther away, the first in row order wins.
        let prev = Tensor::from_vec(vec![0.04, 0.2, 0., 0., 0.2, 0.04, 0., 0.2, 0.], [1, 3, 1, 3])?;
        let y = feedback(false, &gray(&[0.; 3]), &prev)?.to_vec::<f32>()?;
        assert!(y[1] > 0. && y[4] == 0. && y[7] == 0.);
        Ok(())
    }

    #[test]
    fn strided_batches_use_only_the_latest_frame_and_obey_the_displacement_bound() -> Result<()> {
        let mut rng = Rng::seed(318);
        let raw = Tensor::randn([2, 3, 7, 12], 0., 0.25, &mut rng).narrow(3, 1, 9)?;
        let prev = Tensor::randn([2, 9, 7, 12], 0., 0.15, &mut rng).narrow(3, 1, 9)?;
        let out = feedback(false, &raw, &prev)?;
        for b in 0..2 {
            let sample = raw.narrow(0, b, 1)?;
            let last = prev.narrow(0, b, 1)?.narrow(1, 6, 3)?;
            let y = feedback(false, &sample, &last)?.to_vec::<f32>()?;
            assert_eq!(out.narrow(0, b, 1)?.to_vec::<f32>()?, y);
            let x = sample.clamp(-1., 1.)?.to_vec::<f32>()?;
            let n = 7 * 9;
            let bound = 0.06 / 2. + 16. * 0.12 / (25. * 5f32.sqrt());
            for i in 0..n {
                let get = |v: &[f32]| [v[i], v[i + n], v[i + 2 * n]];
                assert!((dist(get(&x), get(&y)) / 3.).sqrt() <= bound + 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn disabled_defaults_raw_endpoints_and_incompatible_inputs() -> Result<()> {
        let cfg: SampleConfig = serde_json::from_str("{}").unwrap();
        assert!(!cfg.color_feedback);
        assert!(serde_json::to_value(cfg).unwrap().get("color_feedback").is_none());
        let ctx = gray(&[0.04]);
        let x = gray(&[0.]);
        assert_eq!(cfg.finish_frame(x.clone(), &ctx, true)?.0.to_vec::<f32>()?, [0.; 3]);
        let enabled = cfg.with_color_feedback(true);
        assert!(serde_json::to_value(enabled).unwrap()["color_feedback"].as_bool().unwrap());
        assert!(SampleConfig { clamp_output: false, ..enabled }.validate().is_err());
        assert!(enabled.finish_frame(x.clone(), &ctx, false).is_err());
        assert!(enabled.finish_frame(x.clone(), &Tensor::zeros([1, 4, 1, 1]), true).is_err());
        let (frame, raw) = enabled.finish_frame(gray(&[f32::INFINITY]), &ctx, true)?;
        assert_eq!(frame.to_vec::<f32>()?, [1.; 3]);
        assert!(raw.to_vec::<f32>()?.iter().all(|v| v.is_infinite()));
        let tracked = x.requires_grad_();
        assert!(enabled.finish_frame(tracked.clone(), &ctx, true).is_err());
        let _ng = no_grad();
        assert!(enabled.finish_frame(tracked, &ctx, true)?.0.to_vec::<f32>()?[0] > 0.);
        Ok(())
    }
}
