//! Newton–Schulz / Polar-FOLO matrix orthogonalisation and geometric aspect scaling for [`super::MuSgd`].

use folo_core::{DType, Tensor};
use serde::{Deserialize, Serialize};

use super::simd::{BIG_THRESH, DOWN_SCALE, axpby_slice, ortho_normalize, sum_sq_f32_slice};
use super::{PAR_THRESHOLD, cpu_fast};
use crate::Result;

/// Geometric spectral conditioning mode of [`super::MuSgd`] (`Conv-GeoMuon`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MuonGeoMode {
    /// Legacy `muon_scale` (`dims[n-2]/dims[n-1]`) and dense orthogonalisation on all rank-2/4 decay weights.
    #[default]
    Legacy,
    /// True 2-D flattened aspect scale `sqrt(max(1, m/n))` + exact zero-GEMM per-channel Polar LMO for depthwise convs.
    Geo,
}

impl MuonGeoMode {
    /// True when this is legacy mode.
    pub fn is_legacy(&self) -> bool {
        *self == MuonGeoMode::Legacy
    }

    /// Canonical lowercase name (`"legacy"`, `"geo"`).
    pub fn as_str(self) -> &'static str {
        match self {
            MuonGeoMode::Legacy => "legacy",
            MuonGeoMode::Geo => "geo",
        }
    }
}

/// Newton–Schulz iterations of [`orthogonalize`].
pub const NS_STEPS: usize = 5;
/// The quintic Newton–Schulz coefficients `(a, b, c)`: `X ← a·X + (b·A + c·A²)·X`, `A = X·Xᵀ`.
pub const NS_COEFFS: (f32, f32, f32) = (3.4445, -4.7750, 2.0315);
/// Fixed 5-step Newton–Schulz schedule (`NS_COEFFS` repeated 5 times).
pub const NS5_SCHEDULE: [(f32, f32, f32); NS_STEPS] = [NS_COEFFS; NS_STEPS];
/// Polar-FOLO 4-step minimax Remez odd-quintic schedule (`l₀ = 5e-3`, step-0 Schatten-4 spectral rescaling).
pub const POLAR4_COEFFS: [(f32, f32, f32); 4] = [
    (4.216_272_4, -12.289_586, 9.009_986),
    (4.152_54, -11.770_327, 8.558_353),
    (3.887_979, -9.771_957, 6.839_154_7),
    (3.287_126, -5.261_409, 3.046_717_4),
];
/// Polar-FOLO 5-step minimax Remez odd-quintic schedule (`l₀ = 1e-3`, step-0 Schatten-4 spectral rescaling).
pub const POLAR5_COEFFS: [(f32, f32, f32); 5] = [
    (4.232_037, -12.420_36, 9.124_008),
    (4.219_302, -12.314_649, 9.031_83),
    (4.165_359_5, -11.873_566, 8.648_002),
    (3.940_082_3, -10.145_948, 7.158_359_5),
    (3.537_624_1, -6.125_873_6, 3.688_620_8),
];
/// Completed-Square degree-9 coefficients `(gamma, delta, eta, xi, c4)` for one `Polar3-CS9` step.
pub type Cs9StepCoeffs = (f32, f32, f32, f32, f32);

/// Polar3-CS9 3-step Completed-Square Paterson–Stockmeyer degree-9 odd polynomial schedule (`l₀ = 4e-3`,
/// step-0 Schatten-8 spectral rescaling).
pub const POLAR3_CS9_COEFFS: [Cs9StepCoeffs; 3] = [
    (-1.149_836, 0.234_306_05, -0.042_710_006, 0.069_763_21, 135.661_48),
    (-1.158_462, 0.242_525_31, -0.298_174_05, 0.491_120_82, 113.502_03),
    (-1.261_140_8, 0.343_998, -1.070_805_2, 1.935_225_4, 29.709_389),
];
/// Added to the Frobenius norm before [`orthogonalize`] divides by it.
pub const NS_EPS: f32 = 1e-7;
/// Row counts within a bucket of the tensor-op path (matrices off the CPU) stay within this factor, which bounds the
/// zero padding. CPU matrices are neither bucketed nor padded.
const BUCKET_SPAN: usize = 16;

/// Orthogonalisation polynomial schedule used by [`super::MuSgd`]'s Muon step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MuonOrtho {
    /// Legacy fixed 5-step quintic Newton–Schulz `(3.4445, -4.7750, 2.0315)`.
    Ns5,
    /// Default Polar-FOLO 4-step minimax Remez odd-quintic schedule with step-0 Schatten-4 spectral rescaling.
    #[default]
    Polar4,
    /// Polar-FOLO 5-step minimax Remez odd-quintic schedule with step-0 Schatten-4 spectral rescaling.
    Polar5,
    /// Polar3-CS9 3-step Completed-Square degree-9 odd polynomial with step-0 Schatten-8 spectral rescaling.
    #[serde(rename = "polar3_cs9")]
    Polar3Cs9,
}

impl MuonOrtho {
    /// True when this is the default [`MuonOrtho::Polar4`] schedule.
    pub fn is_default(&self) -> bool {
        *self == MuonOrtho::Polar4
    }

    /// Per-step odd-quintic coefficients `(a_k, b_k, c_k)` (empty for `Polar3Cs9`; use [`Self::cs9_schedule`]).
    pub fn schedule(self) -> &'static [(f32, f32, f32)] {
        match self {
            MuonOrtho::Ns5 => &NS5_SCHEDULE,
            MuonOrtho::Polar4 => &POLAR4_COEFFS,
            MuonOrtho::Polar5 => &POLAR5_COEFFS,
            MuonOrtho::Polar3Cs9 => &[],
        }
    }

    /// Per-step Completed-Square degree-9 coefficients `(gamma, delta, eta, xi, c4)` when `Polar3Cs9`.
    pub fn cs9_schedule(self) -> Option<&'static [Cs9StepCoeffs]> {
        matches!(self, MuonOrtho::Polar3Cs9).then_some(&POLAR3_CS9_COEFFS[..])
    }

    /// True when this schedule uses the Completed-Square degree-9 polynomial (`Polar3Cs9`).
    pub fn is_cs9(self) -> bool {
        self == MuonOrtho::Polar3Cs9
    }

    /// Whether step 0 applies zero-extra-GEMM Schatten-4 (or Schatten-8 for `Polar3Cs9`) spectral rescaling.
    pub fn schatten4(self) -> bool {
        !matches!(self, MuonOrtho::Ns5)
    }

    /// Canonical lowercase name (`"ns5"`, `"polar4"`, `"polar5"`, `"polar3_cs9"`).
    pub fn as_str(self) -> &'static str {
        match self {
            MuonOrtho::Ns5 => "ns5",
            MuonOrtho::Polar4 => "polar4",
            MuonOrtho::Polar5 => "polar5",
            MuonOrtho::Polar3Cs9 => "polar3_cs9",
        }
    }
}

/// The scale [`super::MuSgd`] gives a parameter's orthogonalised update: `sqrt(max(1, d₋₂ / d₋₁))`.
pub fn muon_scale(dims: &[usize]) -> f32 {
    let n = dims.len();
    if n < 2 { 1.0 } else { (dims[n - 2] as f32 / dims[n - 1] as f32).max(1.0).sqrt() }
}

/// True 2-D flattened aspect scale for `Conv-GeoMuon`: `sqrt(max(1, m / n))`.
pub fn muon_scale_geo(dims: &[usize]) -> f32 {
    if dims.len() < 2 {
        return 1.0;
    }
    let rows = dims[0];
    let cols = dims.iter().product::<usize>() / rows.max(1);
    if cols == 0 { 1.0 } else { (rows as f32 / cols as f32).max(1.0).sqrt() }
}

/// Newton–Schulz orthogonalisation of one matrix `g` using [`MuonOrtho::Ns5`].
pub fn orthogonalize(g: &Tensor) -> Result<Tensor> {
    orthogonalize_with(g, MuonOrtho::Ns5)
}

/// [`orthogonalize`] with a chosen [`MuonOrtho`] schedule.
pub fn orthogonalize_with(g: &Tensor, ortho: MuonOrtho) -> Result<Tensor> {
    Ok(orthogonalize_many_with(std::slice::from_ref(g), ortho)?.remove(0))
}

/// [`super::MuSgd`]'s update directions for `us` (rank ≥ 2) using legacy [`MuonOrtho::Ns5`].
pub fn orthogonalize_many(us: &[Tensor]) -> Result<Vec<Tensor>> {
    orthogonalize_many_with(us, MuonOrtho::Ns5)
}

/// [`super::MuSgd`]'s update directions for `us` (rank ≥ 2) using `ortho` and [`muon_scale`].
pub fn orthogonalize_many_with(us: &[Tensor], ortho: MuonOrtho) -> Result<Vec<Tensor>> {
    orthogonalize_many_geo(us, ortho, MuonGeoMode::Legacy)
}

#[inline]
fn inv_alpha_powers(alpha: f32) -> (f32, f32, f32) {
    let inv_a = if alpha == 0.0 { 0.0 } else { 1.0 / alpha };
    let ia2 = inv_a * inv_a;
    (inv_a, ia2, ia2 * ia2)
}

#[inline]
fn add_diag(aa_b: &mut [f32], rmax: usize, delta: f32) {
    for r in 0..rmax {
        aa_b[r * rmax + r] += delta;
    }
}

/// `dst = a·dst + b·src` on CPU tensors.
fn axpby(dst: &Tensor, src: &Tensor, a: f32, b: f32) -> Result<()> {
    src.with_f32_slice(|s| dst.update_f32(|d| axpby_slice(d, s, a, b)))??;
    Ok(())
}

fn tensor_inv_alpha(
    src: &Tensor,
    norm: &Tensor,
    eps_s: Option<&Tensor>,
    sqrts: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    let mut alpha = src.square()?.sum([1, 2], true)?;
    for _ in 0..sqrts {
        alpha = alpha.sqrt()?;
    }
    let alpha = alpha.add(&eps_s.expect("s4 enabled").div(norm)?)?;
    let zeros = Tensor::zeros_with(alpha.shape(), DType::F32, alpha.device())?;
    let inv_a = alpha.eq_scalar(0.0)?.where_cond(&zeros, &alpha.recip()?)?;
    let ia2 = inv_a.square()?;
    Ok((inv_a, ia2.clone(), ia2.square()?))
}

fn tensor_step_x(x: &Tensor, bm: &Tensor, k: f32, inv_a: Option<&Tensor>) -> Result<Tensor> {
    match inv_a {
        Some(ia) => Ok(x.mul(&ia.mul_scalar(k)?)?.add(&bm.matmul(x)?.mul(ia)?)?),
        None => Ok(x.mul_scalar(k)?.add(&bm.matmul(x)?)?),
    }
}

fn gram(x: &Tensor) -> Result<Tensor> {
    Ok(x.matmul(&x.transpose(1, 2)?.contiguous()?)?)
}

/// Orthogonalise the CPU matrix `x` (`[1, r, c]`, `r <= c`) in place.
fn ortho_cpu(x: &Tensor, ortho: MuonOrtho) -> Result<()> {
    let (r, use_s4) = (x.dims()[1], ortho.schatten4());
    let (norm, eps_s) = x.update_f32(|xs| ortho_normalize(xs, use_s4, NS_EPS))?;
    // Step 0 rescales by the Schatten norm `alpha`: powers 1, 2 and 4 of `1/alpha`. Later steps have `alpha = 1`.
    let inv_powers = |t: &Tensor, sqrts: usize| -> Result<(f32, f32, f32)> {
        let sq = t.with_f32_slice(|v| sum_sq_f32_slice(v, 1.0))?;
        Ok(inv_alpha_powers((0..sqrts).fold(sq, |v, _| v.sqrt()) + eps_s / norm))
    };
    if let Some(cs9) = ortho.cs9_schedule() {
        for (step, &(gamma, delta, eta, xi, c4)) in cs9.iter().enumerate() {
            let am = gram(x)?;
            let aa = am.matmul(&am)?;
            let (ia, ia2, ia4) = if step == 0 { inv_powers(&aa, 3)? } else { (1.0, 1.0, 1.0) };
            axpby(&aa, &am, ia4, gamma * ia2)?;
            aa.update_f32(|s| add_diag(s, r, delta))?;
            let s2 = aa.matmul(&aa)?;
            axpby(&s2, &am, c4, eta * ia * ia)?;
            axpby(x, &s2.matmul(x)?, xi * ia, ia)?;
        }
        return Ok(());
    }
    for (step, &(a, b, c)) in ortho.schedule().iter().enumerate() {
        let am = gram(x)?;
        let aa = am.matmul(&am)?;
        let (ia, ia2, ia4) = if step == 0 && use_s4 { inv_powers(&am, 2)? } else { (1.0, 1.0, 1.0) };
        axpby(&aa, &am, c * ia4, b * ia2)?;
        axpby(x, &aa.matmul(x)?, a * ia, ia)?;
    }
    Ok(())
}

/// The scaled update direction of `u` from its orthogonalised matrix `o` (`t`: orthogonalised transposed).
fn direction(o: &Tensor, t: bool, u: &Tensor, geo: MuonGeoMode) -> Result<Tensor> {
    let o = if t { o.transpose(0, 1)? } else { o.clone() };
    let s = if geo == MuonGeoMode::Legacy { muon_scale(u.dims()) } else { muon_scale_geo(u.dims()) };
    let o = o.contiguous()?.reshape(u.shape().clone())?;
    Ok(if s != 1.0 { o.mul_scalar(s)? } else { o })
}

/// [`orthogonalize_many_geo`] for the matrices that pass [`cpu_fast`], each at its own size: `(index into us,
/// direction)` in any order. Batching only saves dispatches, which cost nothing here, while zero padding to a common
/// row count multiplies the cubic work.
fn ortho_cpu_many(
    us: &[Tensor],
    mats: &[(usize, Tensor, bool)],
    ortho: MuonOrtho,
    geo: MuonGeoMode,
) -> Result<Vec<(usize, Tensor)>> {
    use rayon::prelude::*;
    let one = |&(i, ref m, t): &(usize, Tensor, bool)| -> Result<(usize, Tensor)> {
        let _g = folo_core::no_grad();
        let (r, c) = (m.dims()[0], m.dims()[1]);
        let x = Tensor::from_vec(m.to_vec::<f32>()?, [1, r, c])?;
        if x.numel() > 0 {
            ortho_cpu(&x, ortho)?;
        }
        Ok((i, direction(&x.reshape([r, c])?, t, &us[i], geo)?))
    };
    // Largest first, so the last tasks to start are short. The GEMMs of a large matrix split further.
    let cost = |m: &Tensor| m.dims()[0].saturating_mul(m.numel());
    let mut order: Vec<_> = mats.iter().collect();
    order.sort_by_key(|(_, m, _)| std::cmp::Reverse(cost(m)));
    let total = order.iter().fold(0usize, |a, (_, m, _)| a.saturating_add(cost(m)));
    if order.len() > 1 && total >= PAR_THRESHOLD {
        folo_core::cpu::in_pool(|| order.into_par_iter().with_max_len(1).map(one).collect())
    } else {
        order.into_iter().map(one).collect()
    }
}

fn ortho_tensor_batch(mut x: Tensor, rmax: usize, ortho: MuonOrtho) -> Result<Tensor> {
    let use_s4 = ortho.schatten4();
    let (norm, eps_s) = if use_s4 {
        let max_abs = x.abs()?.max([1, 2], true)?;
        let one = max_abs.ones_like()?;
        let scale = max_abs.gt_scalar(BIG_THRESH)?.where_cond(&one.mul_scalar(DOWN_SCALE)?, &one)?;
        let (xs, eps_s) = (x.mul(&scale)?, scale.mul_scalar(NS_EPS)?);
        let norm = xs.square()?.sum([1, 2], true)?.sqrt()?.add(&eps_s)?;
        x = xs.div(&norm)?;
        (norm, Some(eps_s))
    } else {
        let norm = x.square()?.sum([1, 2], true)?.sqrt()?.add_scalar(NS_EPS)?;
        x = x.div(&norm)?;
        (norm, None)
    };
    if let Some(cs9) = ortho.cs9_schedule() {
        let mut eye_v = vec![0.0f32; rmax * rmax];
        add_diag(&mut eye_v, rmax, 1.0);
        let eye = Tensor::from_vec(eye_v, [1, rmax, rmax])?.to_device(x.device())?;
        for (step, &(gamma, delta, eta, xi, c4)) in cs9.iter().enumerate() {
            let am = gram(&x)?;
            let a2 = am.matmul(&am)?;
            let (bm, inv_a) = if step == 0 {
                let (inv_a, ia2, ia4) = tensor_inv_alpha(&a2, &norm, eps_s.as_ref(), 3)?;
                let s0 =
                    eye.mul_scalar(delta)?.add(&am.mul(&ia2.mul_scalar(gamma)?)?)?.add(&a2.mul(&ia4)?)?;
                (am.mul(&ia2.mul_scalar(eta)?)?.add(&s0.matmul(&s0)?.mul_scalar(c4)?)?, Some(inv_a))
            } else {
                let sm = eye.mul_scalar(delta)?.add(&am.mul_scalar(gamma)?)?.add(&a2)?;
                (am.mul_scalar(eta)?.add(&sm.matmul(&sm)?.mul_scalar(c4)?)?, None)
            };
            x = tensor_step_x(&x, &bm, xi, inv_a.as_ref())?;
        }
        return Ok(x);
    }
    for (step, &(a, b, c)) in ortho.schedule().iter().enumerate() {
        let am = gram(&x)?;
        let (bm, inv_a) = if step == 0 && use_s4 {
            let (inv_a, ia2, ia4) = tensor_inv_alpha(&am, &norm, eps_s.as_ref(), 2)?;
            (am.mul(&ia2.mul_scalar(b)?)?.add(&am.matmul(&am)?.mul(&ia4.mul_scalar(c)?)?)?, Some(inv_a))
        } else {
            (am.mul_scalar(b)?.add(&am.matmul(&am)?.mul_scalar(c)?)?, None)
        };
        x = tensor_step_x(&x, &bm, a, inv_a.as_ref())?;
    }
    Ok(x)
}

/// [`orthogonalize_many_with`] extended with [`MuonGeoMode`] (true 2-D aspect scaling).
pub(super) fn orthogonalize_many_geo(
    us: &[Tensor],
    ortho: MuonOrtho,
    geo: MuonGeoMode,
) -> Result<Vec<Tensor>> {
    let _g = folo_core::no_grad();
    let mut mats = Vec::with_capacity(us.len());
    for (i, u) in us.iter().enumerate() {
        let d = u.dims();
        invalid_if!(d.len() < 2, "musgd: orthogonalize needs rank >= 2, got {d:?}");
        let m = u.reshape([d[0], u.numel() / d[0].max(1)])?;
        let t = m.dims()[0] > m.dims()[1];
        let m = if t { m.transpose(0, 1)?.contiguous()? } else { m.contiguous()? };
        mats.push((i, m, t));
    }
    // A companion on a GPU must not move CPU matrices to the padded path.
    let (cpu, mats): (Vec<_>, Vec<_>) = mats.into_iter().partition(|(_, m, _)| cpu_fast(&[m]));
    let mut out: Vec<Option<Tensor>> = vec![None; us.len()];
    for (i, o) in ortho_cpu_many(us, &cpu, ortho, geo)? {
        out[i] = Some(o);
    }
    let mut by_cols: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut order: Vec<usize> = (0..mats.len()).collect();
    order.sort_by_key(|&k| (mats[k].1.dims()[1], std::cmp::Reverse(mats[k].1.dims()[0]), k));
    for k in order {
        let (r, c) = (mats[k].1.dims()[0], mats[k].1.dims()[1]);
        match by_cols.last_mut() {
            Some((cc, ks)) if *cc == c && mats[ks[0]].1.dims()[0] <= BUCKET_SPAN * r => ks.push(k),
            _ => by_cols.push((c, vec![k])),
        }
    }
    for (_, ks) in by_cols {
        let rmax = mats[ks[0]].1.dims()[0];
        let padded = ks
            .iter()
            .map(|&k| {
                let m = &mats[k].1;
                let r = m.dims()[0];
                if r == rmax { Ok(m.clone()) } else { m.pad(&[(0, rmax - r), (0, 0)], 0.0) }
            })
            .collect::<folo_core::Result<Vec<_>>>()?;
        let mut x = Tensor::stack(&padded, 0)?;
        if x.numel() > 0 {
            x = ortho_tensor_batch(x, rmax, ortho)?;
        }
        for (j, &k) in ks.iter().enumerate() {
            let (i, m, t) = &mats[k];
            let (r, c) = (m.dims()[0], m.dims()[1]);
            let o = x.narrow(0, j, 1)?.narrow(1, 0, r)?.reshape([r, c])?;
            out[*i] = Some(direction(&o, *t, &us[*i], geo)?);
        }
    }
    Ok(out.into_iter().map(|o| o.expect("every matrix has a direction")).collect())
}
