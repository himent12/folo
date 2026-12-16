//! A small learned RGB update after each solve. Read the same immutable
//! three-frame neighborhood for all pixels, including across worker seams.

mod stencil;

use folo_core::{DType, Tensor};

use crate::error::Result;
use stencil::{Patch, Rgb};

/// The analytic correction is the anchor. Limit the learned difference
/// separately so a single step moves by at most another 0.10 RGB RMS.
#[inline]
fn correct(Patch { features, directions, proposal, prior }: Patch) -> Rgb {
    let gains = folo_gpu::kernels::vision::motion_gains(features);
    let mut diff = [0.; 3];
    for (gain, direction) in gains.into_iter().zip(directions) {
        for j in 0..3 {
            diff[j] += gain * direction[j];
        }
    }
    let [r, g, b] = diff;
    let amplitude = ((r * r + g * g + b * b) / 3.).sqrt();
    let gain = 0.1 / amplitude.max(0.1);
    let rgb: Rgb = std::array::from_fn(|i| proposal[i] + (prior[i] + diff[i] * gain));
    if rgb.into_iter().all(f32::is_finite) { rgb.map(|v| v.clamp(-1., 1.)) } else { proposal }
}

fn render(dst: &mut [f32], frames: [&[f32]; 3], h: usize, w: usize) {
    let (r, gb) = dst.split_at_mut(h * w);
    let (g, b) = gb.split_at_mut(h * w);
    let tile = |offset: usize, r: &mut [f32], g: &mut [f32], b: &mut [f32]| {
        for (j, ((r, g), b)) in r.iter_mut().zip(g).zip(b).enumerate() {
            [*r, *g, *b] = correct(stencil::patch(frames, h, w, offset + j));
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if h * w >= 1024 {
        use rayon::prelude::*;
        const PIXELS: usize = 256;
        r.par_chunks_mut(PIXELS)
            .zip(g.par_chunks_mut(PIXELS))
            .zip(b.par_chunks_mut(PIXELS))
            .enumerate()
            .for_each(|(i, ((r, g), b))| tile(i * PIXELS, r, g, b));
        return;
    }
    tile(0, r, g, b);
}

pub(super) fn apply(raw: &Tensor, history: &Tensor, [_, cc, h, w]: [usize; 4]) -> Result<Tensor> {
    let keep = cc.min(6);
    let past = history.narrow(1, cc - keep, keep)?.to_dtype(DType::F32)?.to_vec::<f32>()?;
    let mut current = raw.to_dtype(DType::F32)?.to_vec::<f32>()?;
    for v in &mut current {
        *v = v.clamp(-1., 1.);
    }
    let frame = 3 * h * w;
    let mut rgb = vec![0.; current.len()];
    // Release the input storage guards before entering the thread pool.
    folo_core::cpu::in_pool(|| {
        for ((out, cur), pair) in
            rgb.chunks_exact_mut(frame).zip(current.chunks_exact(frame)).zip(past.chunks_exact(keep * h * w))
        {
            let prev = &pair[pair.len() - frame..];
            let older = &pair[..frame];
            render(out, [cur, prev, older], h, w);
        }
    });
    Ok(Tensor::from_vec(rgb, raw.dims())?.to_dtype(raw.dtype())?)
}

#[cfg(test)]
mod tests {
    use crate::{Result, SampleConfig};
    use folo_core::{DType, Tensor, rng::Rng};

    #[test]
    fn motion_feedback_defaults_clamp_and_tracking_contract() -> Result<()> {
        let base: SampleConfig = serde_json::from_str("{}").unwrap();
        assert!(!base.uses_rgb_feedback());
        assert!(serde_json::to_value(base).unwrap().get("motion_feedback").is_none());
        let cfg = base.with_motion_feedback(true);
        assert!(serde_json::to_value(cfg).unwrap()["motion_feedback"].as_bool().unwrap());
        assert!(cfg.with_color_feedback(true).validate().is_err());
        assert!(SampleConfig { clamp_output: false, ..cfg }.validate().is_err());
        let prev = Tensor::full([1, 3, 1, 1], 0.25);
        let raw = Tensor::full([1, 3, 1, 1], 0.25);
        assert!(cfg.finish_frame(raw.clone(), &prev, false).is_err());
        assert!(cfg.with_color_feedback(true).finish_frame(raw.clone(), &prev, true).is_err());
        assert_eq!(cfg.finish_frame(raw.clone(), &prev, true)?.0.to_vec::<f32>()?, [0.25; 3]);
        let x = raw.requires_grad_();
        assert!(cfg.finish_frame(x, &prev, true).is_err());
        let (y, endpoint) = cfg.finish_frame(Tensor::full([1, 3, 1, 1], f32::INFINITY), &prev, true)?;
        assert!(endpoint.to_vec::<f32>()?.iter().all(|x| x.is_infinite()));
        assert!(y.to_vec::<f32>()?.iter().all(|x| x.abs() <= 1.));
        Ok(())
    }

    #[test]
    fn motion_feedback_uses_two_frames_and_bounds_every_update() -> Result<()> {
        let mut rng = Rng::seed(821730);
        let (h, w) = (33, 35);
        let full = Tensor::randn([2, 9, h, w], 0., 0.18, &mut rng);
        let pair = full.narrow(1, 3, 6)?;
        let last = full.narrow(1, 6, 3)?;
        let repeated = Tensor::cat(&[last.clone(), last.clone()], 1)?;
        let raw = Tensor::randn([2, 3, h, w], 0., 0.3, &mut rng);
        let cfg = SampleConfig::default().with_motion_feedback(true);
        let render = |x: &Tensor| -> Result<Vec<f32>> {
            Ok(cfg.finish_frame(raw.clone(), x, true)?.0.to_vec::<f32>()?)
        };
        let all = render(&full)?;
        assert_eq!(all, render(&pair)?);
        assert_eq!(render(&last)?, render(&repeated)?);
        assert_ne!(all, render(&last)?);
        let base = SampleConfig::default()
            .with_color_feedback(true)
            .finish_frame(raw.clone(), &full, true)?
            .0
            .to_vec::<f32>()?;
        for (a, b) in all.chunks_exact(3 * h * w).zip(base.chunks_exact(3 * h * w)) {
            for i in 0..h * w {
                let mut e = 0.;
                for j in [i, i + h * w, i + 2 * h * w] {
                    assert!(a[j].abs() <= 1.);
                    e += (a[j] - b[j]).powi(2);
                }
                assert!((e / 3.).sqrt() <= 0.100002);
            }
        }
        let (out, _) = cfg.finish_frame(raw.to_dtype(DType::F16)?, &full.to_dtype(DType::F16)?, true)?;
        assert_eq!(out.dtype(), DType::F16);
        Ok(())
    }

    #[test]
    fn motion_feedback_matches_a_float64_reference_at_every_border() -> Result<()> {
        let frame = |z: i32| {
            Tensor::from_vec(
                (0..18)
                    .map(|i| (((i * 17 + z * 23 + i * i * 3) % 53 - 26) as f32) * 0.004)
                    .collect::<Vec<_>>(),
                [1, 3, 2, 3],
            )
        };
        let history = Tensor::cat(&[frame(2)?, frame(1)?], 1)?;
        let (got, _) =
            SampleConfig::default().with_motion_feedback(true).finish_frame(frame(0)?, &history, true)?;
        // Independent double-precision evaluation of the eight RGB directions,
        // normalizers, dense layers and bounded residual on this 2x3 fixture.
        let expected = [
            -0.04431837,
            -0.00699049,
            0.01098027,
            -0.04818073,
            -0.04036099,
            0.00322616,
            0.07892748,
            0.01395186,
            -0.04162511,
            -0.03673634,
            0.02067889,
            -0.02646099,
            -0.05950476,
            -0.00192128,
            -0.02000923,
            -0.04070116,
            -0.00929723,
            0.02887849,
        ];
        for (x, y) in got.to_vec::<f32>()?.into_iter().zip(expected) {
            assert!((x - y).abs() < 2e-6, "{x} vs {y}");
        }
        Ok(())
    }
}
