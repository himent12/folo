//! NorMuon: Neuron-wise Adaptive Second-Moment Orthogonalized Momentum
//! (Li et al. 2025, arXiv:2510.05491).
//!
//! After Muon orthogonalisation produces `O` (viewed as a 2-D matrix `[m, n]` where `m = dims[0]`
//! is the output-neuron / output-channel dimension and `n = numel / m`), NorMuon tracks a compact
//! per-row second-moment EMA `v` of length `m` (zero-initialised):
//! ```text
//! row_mean_sq[i] = (1 / n) * sum_j O[i, j]^2
//! v[i]           = beta2 * v[i] + (1 - beta2) * row_mean_sq[i]
//! O_hat[i, j]    = O[i, j] / sqrt(v[i] + eps)
//! O_out          = O_hat * (||O||_F / (||O_hat||_F + eps))
//! ```
//! Frobenius-norm-preserving rescaling keeps the total update magnitude aligned with Muon's
//! spectral trust region while equalising under-utilised vs dominant output neurons. Because any
//! uniform scalar factor on `v` cancels under Frobenius rescaling (when `v >> eps`), zero
//! initialisation works cleanly from step 1 without a separate per-parameter step counter.

use std::collections::HashMap;

use folo_core::backend::OptimStep;
use folo_core::{DType, Tensor};
use serde::{Deserialize, Serialize};

use super::simd::sum_sq_f32_slice;
use super::{ParamGroup, cpu_fast};
use crate::{Error, Result};

/// Default second-moment EMA decay `beta2` for NorMuon (Li et al. 2025, arXiv:2510.05491).
pub const NORMUON_DEFAULT_BETA2: f64 = 0.95;

/// Default numerical stability constant `eps` for NorMuon.
pub const NORMUON_DEFAULT_EPS: f64 = 1e-10;

/// Configuration for NorMuon neuron-wise second-moment normalisation (Li et al. 2025, arXiv:2510.05491).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NorMuonConfig {
    /// Exponential moving average decay `beta2` in `[0.0, 1.0)` for per-row second moments (default `0.95`).
    pub beta2: f64,
    /// Numerical stability constant `eps > 0` added inside `sqrt(v + eps)` and `||O_hat||_F + eps`
    /// (default `1e-10`).
    pub eps: f64,
}

impl Default for NorMuonConfig {
    fn default() -> Self {
        Self { beta2: NORMUON_DEFAULT_BETA2, eps: NORMUON_DEFAULT_EPS }
    }
}

impl NorMuonConfig {
    /// Create a [`NorMuonConfig`] with the given `beta2` and default [`NORMUON_DEFAULT_EPS`].
    pub fn new(beta2: f64) -> Self {
        Self { beta2, eps: NORMUON_DEFAULT_EPS }
    }

    /// Override `eps`.
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Validate that `beta2` is finite in `[0.0, 1.0)` and `eps` is finite and strictly positive.
    pub fn validate(&self) -> Result<()> {
        if self.beta2.is_finite()
            && (0.0..1.0).contains(&self.beta2)
            && self.eps.is_finite()
            && self.eps > 0.0
        {
            Ok(())
        } else {
            Err(Error::Invalid(format!("normuon: expected 0 <= beta2 < 1 and eps > 0, got {self:?}")))
        }
    }
}

/// Optional neuron-wise second-moment normalisation mode for [`super::MuSgd`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "lowercase")]
pub enum MuonNormMode {
    /// Disabled (standard Muon orthogonalised update, 100% bit-identical to legacy `MuSgd`).
    #[default]
    None,
    /// NorMuon neuron-wise (per-row) second-moment normalisation with Frobenius-norm-preserving rescaling.
    NorMuon(NorMuonConfig),
}

impl MuonNormMode {
    /// True when neuron-wise normalisation is disabled.
    pub fn is_none(&self) -> bool {
        matches!(self, MuonNormMode::None)
    }

    /// The active [`NorMuonConfig`], if NorMuon is enabled.
    pub fn config(&self) -> Option<NorMuonConfig> {
        match *self {
            MuonNormMode::None => None,
            MuonNormMode::NorMuon(cfg) => Some(cfg),
        }
    }

    /// Validate the mode configuration.
    pub fn validate(&self) -> Result<()> {
        match self {
            MuonNormMode::None => Ok(()),
            MuonNormMode::NorMuon(cfg) => cfg.validate(),
        }
    }

    /// Canonical lowercase name (`"none"`, `"normuon"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            MuonNormMode::None => "none",
            MuonNormMode::NorMuon(_) => "normuon",
        }
    }
}

/// Zero-allocation in-place CPU NorMuon kernel on contiguous `f32` slices:
/// updates `v[0..rows]` and normalises `o[0..rows * cols]` in place with Frobenius-norm preservation.
pub(super) fn normuon_apply_slice(
    o: &mut [f32],
    v: &mut [f32],
    rows: usize,
    cols: usize,
    beta2: f32,
    eps: f32,
) {
    assert_eq!(o.len(), rows * cols);
    assert_eq!(v.len(), rows);
    if rows == 0 || cols == 0 {
        return;
    }
    let one_minus_b2 = 1.0f32 - beta2;
    let inv_cols = 1.0f32 / (cols as f32);

    let mut orig_sq_sum = 0.0f32;
    let mut hat_sq_sum = 0.0f32;
    for (row, vi) in o.chunks_exact_mut(cols).zip(v.iter_mut()) {
        let row_sq = sum_sq_f32_slice(row, 1.0);
        orig_sq_sum += row_sq;
        let row_mean_sq = row_sq * inv_cols;
        let nv = beta2 * *vi + one_minus_b2 * row_mean_sq;
        *vi = nv;
        let denom = (nv + eps).sqrt();
        for x in row.iter_mut() {
            *x /= denom;
        }
        hat_sq_sum += sum_sq_f32_slice(row, 1.0);
    }

    let scale = orig_sq_sum.sqrt() / (hat_sq_sum.sqrt() + eps);
    for x in o.iter_mut() {
        *x *= scale;
    }
}

fn update_v_tensor(v: &Tensor, row_mean_sq: &Tensor, beta2: f32, one_minus_b2: f32) -> Result<()> {
    if !v.device().is_cpu()
        && v.optimizer_step_(row_mean_sq, &[], &OptimStep::Axpby { a: beta2, b: one_minus_b2 })?
    {
        return Ok(());
    }
    if beta2 != 1.0 {
        v.mul_scalar_assign(beta2)?;
    }
    v.add_scaled_assign(row_mean_sq, one_minus_b2)?;
    Ok(())
}

/// Apply NorMuon normalisation to orthogonalised update `o` (updating `v` of shape `[dims[0]]` in place),
/// returning `O_out` with the same shape as `o`. Uses tensor ops with zero host synchronisation on GPU.
pub(super) fn normuon_apply_tensor(o: &Tensor, v: &Tensor, cfg: NorMuonConfig) -> Result<Tensor> {
    let dims = o.dims();
    if dims.len() < 2 {
        return Err(Error::Invalid(format!("normuon: expected rank >= 2, got {dims:?}")));
    }
    let rows = dims[0];
    let cols = o.numel() / rows.max(1);
    if rows == 0 || cols == 0 {
        return Ok(o.clone());
    }
    let (beta2, eps) = (cfg.beta2 as f32, cfg.eps as f32);
    if cpu_fast(&[o, v]) && !o.same_storage(v) {
        let mut out = o.with_f32_slice(<[f32]>::to_vec)?;
        v.update_f32(|vs| normuon_apply_slice(&mut out, vs, rows, cols, beta2, eps))?;
        return Ok(Tensor::from_vec(out, o.shape().clone())?);
    }
    normuon_apply_tensor_generic(o, v, rows, cols, beta2, eps)
}

/// Apply NorMuon normalisation to `o` in place when on contiguous CPU (zero allocations), or via
/// zero-host-sync tensor ops on GPU / non-contiguous tensors.
pub(super) fn normuon_apply_inplace(o: &mut Tensor, v: &Tensor, cfg: NorMuonConfig) -> Result<()> {
    let dims = o.dims();
    if dims.len() < 2 {
        return Err(Error::Invalid(format!("normuon: expected rank >= 2, got {dims:?}")));
    }
    let rows = dims[0];
    let cols = o.numel() / rows.max(1);
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    let (beta2, eps) = (cfg.beta2 as f32, cfg.eps as f32);
    if cpu_fast(&[o, v]) && !o.same_storage(v) {
        v.update_f32(|vs| o.update_f32(|os| normuon_apply_slice(os, vs, rows, cols, beta2, eps)))??;
        return Ok(());
    }
    *o = normuon_apply_tensor_generic(o, v, rows, cols, beta2, eps)?;
    Ok(())
}

fn normuon_apply_tensor_generic(
    o: &Tensor,
    v: &Tensor,
    rows: usize,
    cols: usize,
    beta2: f32,
    eps: f32,
) -> Result<Tensor> {
    let one_minus_b2 = 1.0f32 - beta2;
    let inv_cols = 1.0f32 / (cols as f32);

    let o_2d = o.contiguous()?.reshape([rows, cols])?;
    let row_sq = o_2d.square()?.sum([1], false)?;
    let orig_norm = row_sq.sum_all()?.sqrt()?;
    let row_mean_sq = row_sq.mul_scalar(inv_cols)?;
    update_v_tensor(v, &row_mean_sq, beta2, one_minus_b2)?;
    let denom = v.add_scalar(eps)?.sqrt()?.reshape([rows, 1])?;
    let o_hat = o_2d.div(&denom)?;
    let hat_norm = o_hat.square()?.sum_all()?.sqrt()?;
    let scale = orig_norm.div(&hat_norm.add_scalar(eps)?)?;
    Ok(o_hat.mul(&scale)?.reshape(o.shape().clone())?)
}

/// Validate and collect `<param>.normuon_v` checkpoint state tensors (`[dims[0]]`, `F32`)
/// for every parameter matching `include`.
pub(super) fn collect_normuon_state(
    groups: &[ParamGroup],
    state: &HashMap<String, Tensor>,
    mut include: impl FnMut(&ParamGroup, &Tensor) -> bool,
    required: bool,
) -> Result<Vec<(usize, usize, Tensor)>> {
    let (mut problems, mut loaded) = (Vec::new(), Vec::new());
    for (gi, g) in groups.iter().enumerate() {
        for (pi, (pname, param)) in g.params.iter().enumerate() {
            if !include(g, param) {
                continue;
            }
            let expected_rows = param.dims()[0];
            let key = format!("{pname}.normuon_v");
            match state.get(&key) {
                Some(t) if t.dims() == [expected_rows] && t.dtype() == DType::F32 => {
                    loaded.push((gi, pi, t.clone()));
                }
                Some(t) => problems.push(format!(
                    "`optim.{key}` is {:?} {}, expected [{expected_rows}] f32",
                    t.dims(),
                    t.dtype(),
                )),
                None if required => problems.push(format!("`optim.{key}` is missing")),
                None => {}
            }
        }
    }
    if problems.is_empty() {
        Ok(loaded)
    } else {
        Err(Error::Load(format!("MuSGD NorMuon state: {}", problems.join("; "))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn normuon_ref_f64(o: &[f64], v: &mut [f64], rows: usize, cols: usize, beta2: f64, eps: f64) -> Vec<f64> {
        let orig_norm = o.iter().map(|x| x * x).sum::<f64>().sqrt();
        let mut o_hat = vec![0.0f64; rows * cols];
        for r in 0..rows {
            let row = &o[r * cols..(r + 1) * cols];
            let row_mean_sq = row.iter().map(|x| x * x).sum::<f64>() / (cols as f64);
            v[r] = beta2 * v[r] + (1.0 - beta2) * row_mean_sq;
            let denom = (v[r] + eps).sqrt();
            for c in 0..cols {
                o_hat[r * cols + c] = row[c] / denom;
            }
        }
        let hat_norm = o_hat.iter().map(|x| x * x).sum::<f64>().sqrt();
        let scale = orig_norm / (hat_norm + eps);
        o_hat.into_iter().map(|x| x * scale).collect()
    }

    #[test]
    fn normuon_matches_f64_reference_preserves_frobenius_and_equalizes_rows() {
        // Row 0 is 10x larger than Row 1, Row 2 is 0.2x, Row 3 is 3x.
        let o_data = vec![
            10.0f32, -8.0, 6.0, 4.0, // row 0 (dominant)
            0.5, -0.4, 0.3, 0.2, // row 1 (weak)
            0.1, 0.1, -0.1, 0.1, // row 2 (very weak)
            3.0, -2.0, 1.0, -4.0, // row 3 (medium)
        ];
        let cfg = NorMuonConfig::default();
        let o_f64: Vec<f64> = o_data.iter().map(|&x| x as f64).collect();
        let mut v_ref = vec![0.0f64; 4];

        let mut o_slice = o_data.clone();
        let mut v_slice = vec![0.0f32; 4];
        let v_gen = Tensor::zeros([4]);

        for _ in 0..3 {
            let want = normuon_ref_f64(&o_f64, &mut v_ref, 4, 4, cfg.beta2, cfg.eps);
            o_slice.copy_from_slice(&o_data);
            normuon_apply_slice(&mut o_slice, &mut v_slice, 4, 4, cfg.beta2 as f32, cfg.eps as f32);

            let o_t = Tensor::from_vec(o_data.clone(), [4, 4]).unwrap();
            let got_gen = normuon_apply_tensor_generic(&o_t, &v_gen, 4, 4, cfg.beta2 as f32, cfg.eps as f32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();

            for (i, ((&a, &b), &w)) in o_slice.iter().zip(&got_gen).zip(&want).enumerate() {
                assert!((a as f64 - w).abs() < 1e-5 * (1.0 + w.abs()), "slice[{i}]: {a} vs {w}");
                assert!((b as f64 - w).abs() < 1e-5 * (1.0 + w.abs()), "gen[{i}]: {b} vs {w}");
            }
            for (r, ((&vs, &vg), &vr)) in
                v_slice.iter().zip(&v_gen.to_vec::<f32>().unwrap()).zip(&v_ref).enumerate()
            {
                assert!((vs as f64 - vr).abs() < 1e-5 * (1.0 + vr.abs()), "v_slice[{r}]: {vs} vs {vr}");
                assert!((vg as f64 - vr).abs() < 1e-5 * (1.0 + vr.abs()), "v_gen[{r}]: {vg} vs {vr}");
            }

            // Frobenius norm preserved.
            let orig_f: f64 = o_data.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let out_f: f64 = o_slice.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            assert!((orig_f - out_f).abs() < 1e-4, "frobenius: {orig_f} vs {out_f}");

            // All 4 output-neuron row norms are equalised!
            let row_norms: Vec<f64> = o_slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|r| r.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt())
                .collect();
            let max_r = row_norms.iter().copied().fold(0.0f64, f64::max);
            let min_r = row_norms.iter().copied().fold(f64::INFINITY, f64::min);
            assert!((max_r - min_r) / max_r < 1e-4, "row norms not equalised: {row_norms:?}");
        }
    }

    #[test]
    fn normuon_edge_cases_and_config_validation() {
        for bad in [
            NorMuonConfig { beta2: -0.01, eps: 1e-10 },
            NorMuonConfig { beta2: 1.0, eps: 1e-10 },
            NorMuonConfig { beta2: f64::NAN, eps: 1e-10 },
            NorMuonConfig { beta2: 0.95, eps: 0.0 },
            NorMuonConfig { beta2: 0.95, eps: -1e-10 },
            NorMuonConfig { beta2: 0.95, eps: f64::INFINITY },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
        assert!(NorMuonConfig::new(0.0).validate().is_ok());
        assert!(NorMuonConfig::default().validate().is_ok());

        // Zero matrix -> finite zeros.
        let mut z = Tensor::zeros([3, 4]);
        let vz = Tensor::zeros([3]);
        normuon_apply_inplace(&mut z, &vz, NorMuonConfig::default()).unwrap();
        assert_eq!(z.to_vec::<f32>().unwrap(), vec![0.0; 12]);
        assert_eq!(vz.to_vec::<f32>().unwrap(), vec![0.0; 3]);

        // Empty matrix -> no-op.
        let mut e = Tensor::zeros([0, 4]);
        let ve = Tensor::zeros([0]);
        normuon_apply_inplace(&mut e, &ve, NorMuonConfig::default()).unwrap();

        // NaN propagation.
        let mut nd = vec![1.0f32; 6];
        nd[2] = f32::NAN;
        let mut nt = Tensor::from_vec(nd, [2, 3]).unwrap();
        let vn = Tensor::zeros([2]);
        normuon_apply_inplace(&mut nt, &vn, NorMuonConfig::default()).unwrap();
        assert!(nt.to_vec::<f32>().unwrap().iter().all(|x| x.is_nan()));
    }
}
