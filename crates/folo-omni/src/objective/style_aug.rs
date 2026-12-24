//! Training-time channel-statistic style mixing (`MixStyle`) for [`super::OmniObjective`].
//!
//! Operates directly on 4-D `[B, C, H, W]` feature maps using pure `folo-core` tensor ops
//! (`wasm32`-clean, CPU + GPU + F16 AMP safe), unlocking domain-invariance regularization for
//! both pixel-space and pre-encoded `WorldVae` latent training where pixel-space HSV jitter
//! cannot run.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_autocast};

use super::loss_helpers::{match_dtype, to_device_f32};
use crate::error::{OmniError, Result, check_prob_f32, check_unit_open_lo_f32};
use crate::model::OmniNeckFeatures;

/// Variance stabilizer inside `sqrt(var + EPS_VAR)` so `1x1` or constant channels always have
/// strictly finite `C^infty` gradients.
const STYLE_VAR_EPS: f32 = 1e-6;

/// Normalization denominator floor `std + STYLE_DENOM_EPS` matching MixStyle re-normalization.
const STYLE_DENOM_EPS: f32 = 1e-5;

/// Training-time MixStyle channel-statistic jitter over a 4-D feature map `[B, C, H, W]`.
///
/// For each batch row selected independently with probability `prob` (when `B >= 2 && prob > 0.0`):
/// 1. Computes per-sample per-channel spatial `(mu, std)` strictly in `F32` (with autocast
///    disabled so `F16` AMP neither overflows variance nor underflows `1e-5`).
/// 2. Pairs every row with a deterministic deranged (`perm[i] != i`) batch partner via Sattolo's
///    cycle permutation and draws `lam ~ U[1 - alpha, 1]`.
/// 3. Mixes channel statistics `mixed_mu = lam * mu + (1 - lam) * perm_mu`,
///    `mixed_std = lam * std + (1 - lam) * perm_std` and re-normalizes:
///    `((x - mu) / (std + 1e-5)) * mixed_std + mixed_mu`.
///
/// Returns `feat.clone()` bit-identically (without touching `rng`) whenever `prob == 0.0` or
/// `B < 2`. Unselected rows retain their exact unmixed values.
pub fn mix_feature_style(feat: &Tensor, prob: f32, alpha: f32, rng: &mut Rng) -> Result<Tensor> {
    const C: &str = "mix_feature_style";
    check_prob_f32(C, "prob", prob)?;
    check_unit_open_lo_f32(C, "alpha", alpha)?;
    let (b, _, _, _) = feat.dims4().map_err(|_| {
        OmniError::Invalid(format!("{C}: expected 4-D feature tensor [B, C, H, W], got {:?}", feat.dims()))
    })?;
    if prob == 0.0 || b < 2 {
        return Ok(feat.clone());
    }

    let mut selected = vec![false; b];
    let mut selected_count = 0usize;
    for s in &mut selected {
        if rng.next_f32() < prob {
            *s = true;
            selected_count += 1;
        }
    }
    if selected_count == 0 {
        return Ok(feat.clone());
    }

    // Deterministic derangement (Sattolo's cycle): guarantees `perm[i] != i` for every `i < b`.
    let mut perm: Vec<u32> = (0..b as u32).collect();
    for i in (1..b).rev() {
        let j = rng.below(i as u64) as usize;
        perm.swap(i, j);
    }

    let lam_lo = (1.0 - alpha).clamp(0.0, 1.0);
    let mut lam_vals = vec![1.0f32; b];
    for (i, &sel) in selected.iter().enumerate() {
        if sel {
            lam_vals[i] = rng.uniform(lam_lo, 1.0);
        }
    }

    let orig_dt = feat.dtype();
    let dev = feat.device();
    let out_f32 = with_autocast(false, || -> Result<Tensor> {
        let xf = match_dtype(feat, DType::F32)?;
        let mu = xf.mean([2, 3], true)?;
        let centered = xf.sub(&mu)?;
        let std = centered.square()?.mean([2, 3], true)?.add_scalar(STYLE_VAR_EPS)?.sqrt()?;

        let perm_idx = {
            let t = Tensor::from_slice(&perm, [b])?;
            if dev.is_cpu() { t } else { t.to_device(dev)? }
        };
        let perm_mu = mu.index_select(0, &perm_idx)?;
        let perm_std = std.index_select(0, &perm_idx)?;

        let lam = to_device_f32(&lam_vals, [b, 1, 1, 1], dev)?;
        let one_minus_lam = lam.rsub_scalar(1.0)?;
        let mixed_mu = lam.mul(&mu)?.add(&one_minus_lam.mul(&perm_mu)?)?;
        let mixed_std = lam.mul(&std)?.add(&one_minus_lam.mul(&perm_std)?)?;

        let styled = centered.div(&std.add_scalar(STYLE_DENOM_EPS)?)?.mul(&mixed_std)?.add(&mixed_mu)?;
        let out = if selected_count == b {
            styled
        } else {
            let sel_vals: Vec<f32> = selected.iter().map(|&s| if s { 1.0 } else { 0.0 }).collect();
            let sel_mask = to_device_f32(&sel_vals, [b, 1, 1, 1], dev)?;
            let keep_mask = sel_mask.rsub_scalar(1.0)?;
            sel_mask.mul(&styled)?.add(&keep_mask.mul(&xf)?)?
        };
        if orig_dt == DType::F16 { Ok(out.clamp(-65_504.0, 65_504.0)?) } else { Ok(out) }
    })?;
    match_dtype(&out_f32, orig_dt)
}

/// Apply [`mix_feature_style`] independently to `n3`, `n4`, `n5`, and optional `n2` neck features during training.
pub(crate) fn mix_neck_features(
    neck: &OmniNeckFeatures,
    prob: f32,
    alpha: f32,
    rng: &mut Rng,
) -> Result<OmniNeckFeatures> {
    if prob == 0.0 {
        return Ok(neck.clone());
    }
    let n3 = mix_feature_style(&neck.n3, prob, alpha, rng)?;
    let n4 = mix_feature_style(&neck.n4, prob, alpha, rng)?;
    let n5 = mix_feature_style(&neck.n5, prob, alpha, rng)?;
    let n2 = neck.n2.as_ref().map(|t| mix_feature_style(t, prob, alpha, rng)).transpose()?;
    Ok(OmniNeckFeatures { n2, n3, n4, n5 })
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};
    use folo_core::{DType, Tensor, with_autocast};

    use super::mix_feature_style;
    use crate::test_util::{max_diff, to_cpu_f32};

    #[test]
    fn mix_feature_style_identity_determinism_and_validation() {
        let mut init_rng = Rng::seed(2101);
        let feat = Tensor::randn([3, 4, 4, 4], 0.0, 1.0, &mut init_rng);

        // Exact identity & zero RNG consumption when prob == 0.0.
        let mut r0 = Rng::seed(42);
        let mut r0_ref = Rng::seed(42);
        let out_p0 = mix_feature_style(&feat, 0.0, 0.3, &mut r0).unwrap();
        assert_eq!(to_cpu_f32(&out_p0), to_cpu_f32(&feat));
        assert_eq!(r0.next_u64(), r0_ref.next_u64(), "prob=0 must not advance rng");

        // Exact identity & zero RNG consumption when B == 1.
        let feat_b1 = Tensor::randn([1, 4, 4, 4], 0.0, 1.0, &mut init_rng);
        let mut r1 = Rng::seed(99);
        let mut r1_ref = Rng::seed(99);
        let out_b1 = mix_feature_style(&feat_b1, 1.0, 0.5, &mut r1).unwrap();
        assert_eq!(to_cpu_f32(&out_b1), to_cpu_f32(&feat_b1));
        assert_eq!(r1.next_u64(), r1_ref.next_u64(), "B=1 must not advance rng");

        // Deterministic seeding: identical seeds -> bit-identical output; different seeds -> distinct.
        let out_a = mix_feature_style(&feat, 1.0, 0.5, &mut Rng::seed(777)).unwrap();
        let out_b = mix_feature_style(&feat, 1.0, 0.5, &mut Rng::seed(777)).unwrap();
        let out_c = mix_feature_style(&feat, 1.0, 0.5, &mut Rng::seed(778)).unwrap();
        let (va, vb, vc, vf) =
            (to_cpu_f32(&out_a), to_cpu_f32(&out_b), to_cpu_f32(&out_c), to_cpu_f32(&feat));
        assert_eq!(
            va.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(max_diff(&out_a, &feat) > 1e-3, "MixStyle with prob=1 must perturb batch stats");
        assert!(va != vc, "different seeds should produce different mixed outputs");
        assert!(vf.iter().all(|v| v.is_finite()) && va.iter().all(|v| v.is_finite()));

        // Partial-selection rows stay bit-identical on unselected rows when prob < 1.0.
        let feat4 = Tensor::randn([4, 4, 4, 4], 0.0, 1.0, &mut Rng::seed(2102));
        let out_half = mix_feature_style(&feat4, 0.5, 0.4, &mut Rng::seed(1234)).unwrap();
        assert_eq!(out_half.dims(), feat4.dims());
        let (v_in, v_out) = (to_cpu_f32(&feat4), to_cpu_f32(&out_half));
        assert!(v_out.iter().all(|v| v.is_finite()));
        let row_len = 4 * 4 * 4;
        let (mut same_rows, mut diff_rows) = (0usize, 0usize);
        for r in 0..4 {
            let a = &v_in[r * row_len..(r + 1) * row_len];
            let b = &v_out[r * row_len..(r + 1) * row_len];
            if a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()) {
                same_rows += 1;
            } else {
                diff_rows += 1;
            }
        }
        assert!(
            same_rows > 0 && diff_rows > 0,
            "expected partial selection with bit-identical unselected rows and perturbed selected rows (same={same_rows}, diff={diff_rows})"
        );

        // Extreme finite F16 inputs must remain finite after F16 cast (clamped to [-65504, 65504]).
        let extreme = Tensor::from_slice(
            &[65_504.0f32, 0.0, 0.0, 0.0, 65_504.0, 65_504.0, 65_504.0, 0.0],
            [2, 1, 2, 2],
        )
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
        let out_f16 = mix_feature_style(&extreme, 1.0, 0.3, &mut Rng::seed(1)).unwrap();
        assert_eq!(out_f16.dtype(), DType::F16);
        assert!(
            to_cpu_f32(&out_f16).iter().all(|v| v.is_finite()),
            "extreme finite F16 MixStyle output must stay finite"
        );

        // Validation guards.
        let mut dummy = Rng::seed(1);
        assert!(mix_feature_style(&feat, -0.1, 0.3, &mut dummy).is_err());
        assert!(mix_feature_style(&feat, 1.1, 0.3, &mut dummy).is_err());
        assert!(mix_feature_style(&feat, 0.5, 0.0, &mut dummy).is_err());
        assert!(mix_feature_style(&feat, 0.5, 1.2, &mut dummy).is_err());
        assert!(mix_feature_style(&Tensor::zeros([2, 4]), 0.5, 0.3, &mut dummy).is_err());
    }

    #[test]
    fn mix_feature_style_finite_diff_grad_flow_and_1x1_safety() {
        let mut rng = Rng::seed(2201);
        let opts = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 3e-2, max_checks: 24, seed: 88 };

        // Standard 4x4 feature map with B=3.
        let x = Tensor::rand_uniform([3, 4, 4, 4], -0.9, 0.9, &mut rng);
        let w = Tensor::randn([3, 4, 4, 4], 0.0, 0.3, &mut rng);
        grad_check_with(
            |ins| {
                let y = mix_feature_style(&ins[0], 1.0, 0.5, &mut Rng::seed(555)).map_err(|e| {
                    folo_core::Error::InvalidArgument { op: "mix_feature_style", msg: e.to_string() }
                })?;
                y.mul(&w)?.mean_all()
            },
            &[x],
            &opts,
        )
        .unwrap();

        // Partial selection (prob = 0.5) also passes exact finite-diff grad check.
        let x_part = Tensor::rand_uniform([4, 3, 2, 2], -0.8, 0.8, &mut rng);
        let w_part = Tensor::randn([4, 3, 2, 2], 0.0, 0.3, &mut rng);
        grad_check_with(
            |ins| {
                let y = mix_feature_style(&ins[0], 0.5, 0.4, &mut Rng::seed(556)).map_err(|e| {
                    folo_core::Error::InvalidArgument { op: "mix_feature_style", msg: e.to_string() }
                })?;
                y.mul(&w_part)?.mean_all()
            },
            &[x_part],
            &opts,
        )
        .unwrap();

        // 1x1 spatial map (e.g. n5 at 32x32) has zero variance; gradients must remain finite & exact.
        let x_1x1 = Tensor::rand_uniform([2, 4, 1, 1], -0.8, 0.8, &mut rng);
        let w_1x1 = Tensor::randn([2, 4, 1, 1], 0.0, 0.3, &mut rng);
        grad_check_with(
            |ins| {
                let y = mix_feature_style(&ins[0], 1.0, 0.5, &mut Rng::seed(557)).map_err(|e| {
                    folo_core::Error::InvalidArgument { op: "mix_feature_style", msg: e.to_string() }
                })?;
                y.mul(&w_1x1)?.mean_all()
            },
            std::slice::from_ref(&x_1x1),
            &opts,
        )
        .unwrap();

        // Autocast-safe F32 output on CPU.
        let y_ac = with_autocast(true, || mix_feature_style(&x_1x1, 1.0, 0.3, &mut Rng::seed(558)).unwrap());
        assert_eq!(y_ac.dtype(), DType::F32);
    }
}
