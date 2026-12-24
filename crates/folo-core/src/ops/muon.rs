//! MuSGD's fused Muon update ([`Tensor::muon_step_many_`]), behind `Backend::muon_step_many`.

use std::collections::HashSet;
use std::sync::Arc;

use super::{check_inplace_grad, dedup_read_guards, with_write_unversioned};
use crate::backend::View;
use crate::{DType, Error, Result, Storage, Tensor};

/// One matrix (or depthwise channel bank) of [`crate::backend::Backend::muon_step_many`].
#[derive(Debug)]
pub struct MuonItem<'a> {
    /// Parameter, updated in place.
    pub param: &'a mut Storage,
    /// Muon momentum buffer (`rows * cols` `F32`, already updated this step).
    pub momentum: View<'a>,
    /// Gradient (`rows * cols` `F32`).
    pub grad: View<'a>,
    /// Optional NorMuon per-row second-moment EMA buffer (`rows` `F32`), updated in place when NorMuon is enabled.
    pub normuon_v: Option<&'a mut Storage>,
    /// Rows (first dimension).
    pub rows: usize,
    /// Columns (product of remaining dimensions).
    pub cols: usize,
    /// Factor of the orthogonalised direction.
    pub scale: f32,
    /// Learning rate applied to this item's orthogonalised direction (`p += (-lr) * O`).
    pub lr: f32,
    /// Exact per-row block-diagonal Polar LMO (depthwise convs).
    pub depthwise: bool,
}

/// Maximum orthogonalisation steps a single [`MuonSettings`] holds.
pub const MAX_MUON_STEPS: usize = 8;

/// Default numerical stability constant for NorMuon (`1e-10`).
pub const DEFAULT_NORMUON_EPS: f32 = 1e-10;

/// Settings of [`crate::backend::Backend::muon_step_many`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuonSettings {
    /// `mu`.
    pub momentum: f32,
    /// Nesterov: `u = g * (1 - mu) + m * mu`; else `u = m`.
    pub nesterov: bool,
    /// Per-step odd-quintic coefficients `(a, b, c)` when `!cs9`.
    pub step_coeffs: [(f32, f32, f32); MAX_MUON_STEPS],
    /// Per-step Completed-Square degree-9 coefficients when `cs9`.
    pub cs9_coeffs: [(f32, f32, f32, f32, f32); MAX_MUON_STEPS],
    /// Use `Polar3-CS9` degree-9 polynomial + step-0 Schatten-8 rescaling.
    pub cs9: bool,
    /// Number of polynomial steps (`<= MAX_MUON_STEPS`).
    pub steps: usize,
    /// Step-0 Schatten-4 spectral rescaling (or Schatten-8 when `cs9`).
    pub schatten4: bool,
    /// Added to Frobenius / row norm before division.
    pub eps: f32,
    /// Learning rate (`p += (-lr) * scale * O`).
    pub lr: f32,
    /// Optional NorMuon per-row second-moment EMA decay `beta2` in `[0, 1)`.
    pub normuon_beta2: Option<f32>,
    /// Numerical stability constant `eps > 0` for NorMuon (`sqrt(v + normuon_eps)` and `||O_hat||_F + normuon_eps`).
    pub normuon_eps: f32,
    /// Cautious sign-agreement update masking (`same_sign(O, g)` with `n / max(active, 1)` rescaling).
    pub cautious: bool,
}

impl MuonSettings {
    fn base(
        momentum: f32,
        nesterov: bool,
        steps: usize,
        schatten4: bool,
        cs9: bool,
        eps: f32,
        lr: f32,
    ) -> Self {
        MuonSettings {
            momentum,
            nesterov,
            steps,
            schatten4,
            cs9,
            eps,
            lr,
            step_coeffs: [(0.0, 0.0, 0.0); MAX_MUON_STEPS],
            cs9_coeffs: [(0.0, 0.0, 0.0, 0.0, 0.0); MAX_MUON_STEPS],
            normuon_beta2: None,
            normuon_eps: DEFAULT_NORMUON_EPS,
            cautious: false,
        }
    }

    /// Enable NorMuon neuron-wise second-moment normalisation with EMA decay `beta2` and stability `eps`.
    pub fn with_normuon(mut self, beta2: f32, eps: f32) -> Self {
        self.normuon_beta2 = Some(beta2);
        self.normuon_eps = eps;
        self
    }

    /// Enable or disable Cautious sign-agreement update masking.
    pub fn with_cautious(mut self, cautious: bool) -> Self {
        self.cautious = cautious;
        self
    }

    /// Per-step odd-quintic schedule (`len <= MAX_MUON_STEPS`) with optional step-0 Schatten-4 rescaling.
    pub fn from_schedule(
        momentum: f32,
        nesterov: bool,
        schedule: &[(f32, f32, f32)],
        schatten4: bool,
        eps: f32,
        lr: f32,
    ) -> Self {
        let mut s = Self::base(momentum, nesterov, schedule.len(), schatten4, false, eps, lr);
        let n = schedule.len().min(MAX_MUON_STEPS);
        s.step_coeffs[..n].copy_from_slice(&schedule[..n]);
        s
    }

    /// Per-step Completed-Square degree-9 schedule (`Polar3-CS9` + step-0 Schatten-8 rescaling).
    pub fn from_cs9(
        momentum: f32,
        nesterov: bool,
        schedule: &[(f32, f32, f32, f32, f32)],
        eps: f32,
        lr: f32,
    ) -> Self {
        let mut s = Self::base(momentum, nesterov, schedule.len(), true, true, eps, lr);
        let n = schedule.len().min(MAX_MUON_STEPS);
        s.cs9_coeffs[..n].copy_from_slice(&schedule[..n]);
        s
    }
}

impl Tensor {
    /// Fused MuSGD Muon update over matrix-shaped parameters; `Ok(false)` if unsupported or ineligible.
    pub fn muon_step_many_(
        params: &[&Tensor],
        momenta: &[&Tensor],
        grads: &[&Tensor],
        scales: &[f32],
        settings: &MuonSettings,
    ) -> Result<bool> {
        Self::muon_step_many_geo_(params, momenta, grads, scales, &vec![false; params.len()], settings)
    }

    /// Extended [`Tensor::muon_step_many_`] with per-parameter `depthwise` flags (`Conv-GeoMuon`).
    pub fn muon_step_many_geo_(
        params: &[&Tensor],
        momenta: &[&Tensor],
        grads: &[&Tensor],
        scales: &[f32],
        depthwise: &[bool],
        settings: &MuonSettings,
    ) -> Result<bool> {
        Self::muon_step_many_ext_(params, momenta, grads, None, scales, None, depthwise, settings)
    }

    /// Extended [`Tensor::muon_step_many_geo_`] with optional NorMuon per-row EMA buffers (`normuon_vs`)
    /// and optional per-parameter learning rates (`lrs`, defaulting to `settings.lr`).
    #[allow(clippy::too_many_arguments)]
    pub fn muon_step_many_ext_(
        params: &[&Tensor],
        momenta: &[&Tensor],
        grads: &[&Tensor],
        normuon_vs: Option<&[&Tensor]>,
        scales: &[f32],
        lrs: Option<&[f32]>,
        depthwise: &[bool],
        settings: &MuonSettings,
    ) -> Result<bool> {
        const OP: &str = "muon_step_many_";
        let n = params.len();
        if momenta.len() != n || grads.len() != n || scales.len() != n || depthwise.len() != n {
            return Err(Error::invalid_arg(
                OP,
                format!(
                    "{n} parameters, {} momenta, {} gradients, {} scales, {} depthwise",
                    momenta.len(),
                    grads.len(),
                    scales.len(),
                    depthwise.len()
                ),
            ));
        }
        if let Some(ls) = lrs
            && ls.len() != n
        {
            return Err(Error::invalid_arg(OP, format!("{n} parameters, {} learning rates", ls.len())));
        }
        match (settings.normuon_beta2, normuon_vs) {
            (Some(b2), Some(vs)) => {
                if vs.len() != n {
                    return Err(Error::invalid_arg(
                        OP,
                        format!("{n} parameters, {} normuon_v buffers", vs.len()),
                    ));
                }
                if !b2.is_finite()
                    || !(0.0..1.0).contains(&b2)
                    || !settings.normuon_eps.is_finite()
                    || settings.normuon_eps <= 0.0
                {
                    return Err(Error::invalid_arg(
                        OP,
                        format!("invalid normuon settings: beta2={b2}, eps={}", settings.normuon_eps),
                    ));
                }
            }
            (Some(_), None) => {
                return Err(Error::invalid_arg(OP, "normuon_beta2 is set but normuon_vs is None"));
            }
            (None, Some(_)) => {
                return Err(Error::invalid_arg(OP, "normuon_vs supplied but normuon_beta2 is None"));
            }
            (None, None) => {}
        }
        let Some(&first) = params.first() else { return Ok(true) };
        check_inplace_grad(OP, params.iter().copied())?;
        if let Some(vs) = normuon_vs {
            check_inplace_grad(OP, vs.iter().copied())?;
        }
        let dev = first.device();
        for (i, ((p, m), g)) in params.iter().zip(momenta).zip(grads).enumerate() {
            if p.rank() < 2 || m.shape() != p.shape() || g.shape() != p.shape() {
                return Err(Error::invalid_arg(
                    OP,
                    format!("parameter {:?}, momentum {:?}, gradient {:?}", p.dims(), m.dims(), g.dims()),
                ));
            }
            if !p.is_dense_f32(dev) || !m.is_dense_f32(dev) || g.dtype() != DType::F32 || g.device() != dev {
                return Ok(false);
            }
            if let Some(vs) = normuon_vs {
                let v = vs[i];
                if v.dims() != [p.dims()[0]] {
                    return Err(Error::invalid_arg(
                        OP,
                        format!("normuon_v {:?} does not match parameter rows [{}]", v.dims(), p.dims()[0]),
                    ));
                }
                if !v.is_dense_f32(dev) {
                    return Ok(false);
                }
            }
        }
        let mut written = HashSet::with_capacity(if normuon_vs.is_some() { 2 * n } else { n });
        let v_iter = normuon_vs.into_iter().flatten().copied();
        if !params.iter().copied().chain(v_iter).all(|t| written.insert(Arc::as_ptr(t.cell())))
            || momenta.iter().chain(grads).any(|t| written.contains(&Arc::as_ptr(t.cell())))
        {
            return Ok(false);
        }
        let (b, (guards, ids)) =
            (first.backend()?, dedup_read_guards(momenta.iter().zip(grads).flat_map(|(&m, &g)| [m, g])));
        if let Some(vs) = normuon_vs {
            let mut targets = Vec::with_capacity(2 * n);
            targets.extend_from_slice(params);
            targets.extend_from_slice(vs);
            with_write_unversioned(&targets, |tw| {
                let (pw, vw) = tw.split_at_mut(n);
                let mut items: Vec<MuonItem<'_>> = (0..n)
                    .zip(pw.iter_mut().zip(vw.iter_mut()))
                    .map(|(i, (pg, vg))| {
                        let rows = params[i].dims()[0];
                        MuonItem {
                            param: pg,
                            momentum: View::new(&guards[ids[2 * i]], momenta[i].layout()),
                            grad: View::new(&guards[ids[2 * i + 1]], grads[i].layout()),
                            normuon_v: Some(vg),
                            rows,
                            cols: params[i].numel() / rows.max(1),
                            scale: scales[i],
                            lr: lrs.map_or(settings.lr, |ls| ls[i]),
                            depthwise: depthwise[i],
                        }
                    })
                    .collect();
                b.muon_step_many(&mut items, settings)
            })
        } else {
            with_write_unversioned(params, |pw| {
                let mut items: Vec<MuonItem<'_>> = (0..n)
                    .zip(pw.iter_mut())
                    .map(|(i, pg)| {
                        let rows = params[i].dims()[0];
                        MuonItem {
                            param: pg,
                            momentum: View::new(&guards[ids[2 * i]], momenta[i].layout()),
                            grad: View::new(&guards[ids[2 * i + 1]], grads[i].layout()),
                            normuon_v: None,
                            rows,
                            cols: params[i].numel() / rows.max(1),
                            scale: scales[i],
                            lr: lrs.map_or(settings.lr, |ls| ls[i]),
                            depthwise: depthwise[i],
                        }
                    })
                    .collect();
                b.muon_step_many(&mut items, settings)
            })
        }
    }
}
