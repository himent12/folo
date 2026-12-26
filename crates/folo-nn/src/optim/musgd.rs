//! MuSGD: SGD plus a Muon (orthogonalised momentum) update on every matrix-shaped weight (docs/MODEL.md §8.2),
//! with optional Polar-FOLO orthogonalisation schedules, `Conv-GeoMuon` depthwise Polar LMO,
//! NorMuon neuron-wise second-moment normalisation, and Cautious update masking.

use std::collections::{HashMap, HashSet};

use folo_core::backend::{MuonSettings, OptimStep};
use folo_core::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};

use super::cautious::muon_cautious_apply_tensor;
use super::normuon::{MuonNormMode, NorMuonConfig, normuon_apply_inplace};
use super::ortho::{MuonGeoMode, MuonOrtho, NS_EPS, muon_scale, muon_scale_geo, orthogonalize_many_geo};
use super::simd::{
    BIG_THRESH, DOWN_SCALE, axpby_slice, muon_dw_polar_fused_slice, muon_dw_polar_step_slice,
    muon_momentum_nesterov_slice,
};
use super::{
    GradRef, GradSource, OptimContract, OptimKind, Optimizer, PAR_THRESHOLD, ParamGroup, Sgd,
    apply_group_contract, check_aliasing, check_grad_shape, collect_f16_shadow_indices, collect_state,
    cpu_fast_disjoint, depthwise_mask, group_contract, is_depthwise_conv_shape, refresh_f16_shadows,
};
use crate::{Error, Result};

/// Weight of the Muon update: `p −= MUON_SCALE · lr · O`.
pub const MUON_SCALE: f64 = 0.2;

/// Whether `name` is a Muon group of [`MuSgd`]: `decay` and its `decay.<suffix>` splits.
pub fn is_muon_group(name: &str) -> bool {
    name == "decay" || name.starts_with("decay.")
}

/// MuSGD, docs/MODEL.md §8.2: orthogonalised Muon update on 2-D/4-D parameters in Muon groups followed by [`Sgd`].
pub struct MuSgd {
    sgd: Sgd,
    muon: Vec<Vec<Option<Tensor>>>,
    normuon_v: Vec<Vec<Option<Tensor>>>,
    weights: MuSgdWeights,
    ortho: MuonOrtho,
    geo: MuonGeoMode,
    norm_mode: MuonNormMode,
}

/// The two factors of a [`MuSgd`] step on a Muon parameter (`muon · lr · O` + SGD at `sgd · lr`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MuSgdWeights {
    /// Weight of the orthogonalised update.
    pub muon: f64,
    /// Weight of the SGD update of a Muon parameter.
    pub sgd: f64,
}

impl Default for MuSgdWeights {
    fn default() -> Self {
        MuSgdWeights { muon: MUON_SCALE, sgd: 1.0 }
    }
}

impl MuSgdWeights {
    /// An error unless both weights are finite and non-negative.
    pub fn validate(&self) -> Result<()> {
        if [self.muon, self.sgd].iter().all(|w| w.is_finite() && *w >= 0.0) {
            Ok(())
        } else {
            Err(Error::Invalid(format!("musgd: weights must be finite and >= 0, got {self:?}")))
        }
    }
}

impl MuSgd {
    /// An optimizer over `groups` with default [`MuSgdWeights`] and [`MuonOrtho::Polar4`].
    pub fn new(groups: Vec<ParamGroup>) -> Result<Self> {
        Self::with_weights(groups, MuSgdWeights::default())
    }

    /// [`MuSgd::new`] with explicit step weights and default [`MuonOrtho::Polar4`].
    pub fn with_weights(groups: Vec<ParamGroup>, weights: MuSgdWeights) -> Result<Self> {
        Self::with_ortho(groups, weights, MuonOrtho::default())
    }

    /// [`MuSgd::with_weights`] with a chosen orthogonalisation schedule [`MuonOrtho`].
    pub fn with_ortho(groups: Vec<ParamGroup>, weights: MuSgdWeights, ortho: MuonOrtho) -> Result<Self> {
        Self::with_ortho_and_geo(groups, weights, ortho, MuonGeoMode::Legacy)
    }

    /// [`MuSgd::with_ortho`] with a chosen geometric conditioning mode [`MuonGeoMode`].
    pub fn with_ortho_and_geo(
        groups: Vec<ParamGroup>,
        weights: MuSgdWeights,
        ortho: MuonOrtho,
        geo: MuonGeoMode,
    ) -> Result<Self> {
        weights.validate()?;
        if geo == MuonGeoMode::Geo {
            Self::validate_depthwise(&groups)?;
        }
        let muon = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let normuon_v = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let mut s = MuSgd {
            sgd: Sgd::new(groups)?,
            muon,
            normuon_v,
            weights,
            ortho,
            geo,
            norm_mode: MuonNormMode::None,
        };
        s.ensure_buffers()?;
        Ok(s)
    }

    /// Enable NorMuon neuron-wise second-moment normalisation (Li et al. 2025, arXiv:2510.05491)
    /// with EMA decay `beta2` (default `0.95`, `eps = 1e-10`).
    pub fn with_normuon(self, beta2: f64) -> Result<Self> {
        self.with_norm_mode(MuonNormMode::NorMuon(NorMuonConfig::new(beta2)))
    }

    /// Set the neuron-wise normalisation mode [`MuonNormMode`] (builder).
    pub fn with_norm_mode(mut self, mode: MuonNormMode) -> Result<Self> {
        self.set_norm_mode(mode)?;
        Ok(self)
    }

    fn validate_depthwise(groups: &[ParamGroup]) -> Result<()> {
        for g in groups.iter().filter(|g| is_muon_group(&g.name)) {
            for (pi, (name, p)) in g.params.iter().enumerate() {
                if g.is_depthwise(pi) && !is_depthwise_conv_shape(p.dims()) {
                    return Err(Error::Invalid(format!(
                        "muon depthwise parameter `{name}` has shape {:?}, expected depthwise conv weight `[C > 1, 1, kH, kW]`",
                        p.dims()
                    )));
                }
            }
        }
        Ok(())
    }

    /// The step weights.
    pub fn weights(&self) -> MuSgdWeights {
        self.weights
    }

    /// The orthogonalisation schedule.
    pub fn ortho(&self) -> MuonOrtho {
        self.ortho
    }

    /// Set the orthogonalisation schedule.
    pub fn set_ortho(&mut self, ortho: MuonOrtho) {
        self.ortho = ortho;
    }

    /// The geometric conditioning mode (`Conv-GeoMuon`).
    pub fn geo_mode(&self) -> MuonGeoMode {
        self.geo
    }

    /// Set the geometric conditioning mode (`Conv-GeoMuon`).
    pub fn set_geo_mode(&mut self, geo: MuonGeoMode) -> Result<()> {
        if geo == MuonGeoMode::Geo {
            Self::validate_depthwise(self.sgd.groups())?;
        }
        self.geo = geo;
        self.ensure_buffers()
    }

    /// The neuron-wise normalisation mode (`NorMuon`).
    pub fn norm_mode(&self) -> MuonNormMode {
        self.norm_mode
    }

    /// Set the neuron-wise normalisation mode (`NorMuon`), validating and allocating/clearing buffers.
    pub fn set_norm_mode(&mut self, mode: MuonNormMode) -> Result<()> {
        mode.validate()?;
        self.norm_mode = mode;
        self.ensure_buffers()
    }

    pub(crate) fn uses_muon(g: &ParamGroup, p: &Tensor) -> bool {
        is_muon_group(&g.name) && matches!(p.rank(), 2 | 4)
    }

    fn ensure_buffers(&mut self) -> Result<()> {
        let want_normuon = self.norm_mode.config().is_some();
        for (gi, g) in self.sgd.groups().iter().enumerate() {
            for (pi, (_, p)) in g.params.iter().enumerate() {
                if Self::uses_muon(g, p) {
                    if self.muon[gi][pi].is_none() {
                        self.muon[gi][pi] = Some(Tensor::zeros_with(p.shape(), DType::F32, p.device())?);
                    }
                    if want_normuon && self.normuon_v[gi][pi].is_none() {
                        self.normuon_v[gi][pi] =
                            Some(Tensor::zeros_with([p.dims()[0]], DType::F32, p.device())?);
                    }
                }
            }
        }
        if !want_normuon {
            for gv in &mut self.normuon_v {
                for v in gv {
                    *v = None;
                }
            }
        }
        Ok(())
    }

    /// The Muon momentum buffer of a parameter, if it has one.
    pub fn muon_buffer(&self, group: usize, param: usize) -> Option<&Tensor> {
        self.muon.get(group)?.get(param)?.as_ref()
    }

    /// The NorMuon per-row second-moment buffer `[dims[0]]` of a parameter, when NorMuon is enabled.
    pub fn normuon_buffer(&self, group: usize, param: usize) -> Option<&Tensor> {
        self.normuon_v.get(group)?.get(param)?.as_ref()
    }

    fn muon_step(&self, grads: &dyn GradSource) -> Result<()> {
        let _g = folo_core::no_grad();
        struct Active<'a> {
            mu: f32,
            nesterov: bool,
            cautious: bool,
            lr: f32,
            ps: Vec<&'a Tensor>,
            bs: Vec<&'a Tensor>,
            vs: Vec<Option<&'a Tensor>>,
            dws: Vec<bool>,
            gs: Vec<GradRef<'a>>,
        }
        let normuon = self.norm_mode.config();
        let mut active: Vec<Active<'_>> = Vec::new();
        for (gi, g) in self.sgd.groups().iter().enumerate() {
            let (mut ps, mut bs, mut vs, mut dws, mut gs) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (pi, (name, p)) in g.params.iter().enumerate() {
                let (Some(b), Some(gr)) = (&self.muon[gi][pi], grads.grad(p)) else { continue };
                check_grad_shape("musgd", name, gr, p)?;
                ps.push(p);
                bs.push(b);
                if normuon.is_some() {
                    vs.push(self.normuon_v[gi][pi].as_ref());
                }
                dws.push(self.geo != MuonGeoMode::Legacy && g.is_depthwise(pi));
                gs.push(GradRef::as_f32(gr)?);
            }
            if !ps.is_empty() {
                active.push(Active {
                    mu: g.momentum as f32,
                    nesterov: g.nesterov,
                    cautious: g.cautious,
                    lr: (self.weights.muon * g.lr) as f32,
                    ps,
                    bs,
                    vs,
                    dws,
                    gs,
                });
            }
        }
        if active.is_empty() {
            return Ok(());
        }
        let scale_of = |p: &Tensor, dw: bool| {
            if dw {
                1.0
            } else if self.geo == MuonGeoMode::Legacy {
                muon_scale(p.dims())
            } else {
                muon_scale_geo(p.dims())
            }
        };
        let first_dev = active[0].ps[0].device();
        let same_lr = active.iter().all(|a| a.lr.to_bits() == active[0].lr.to_bits());
        let use_ext = normuon.is_some() || active[0].cautious;
        let (step_lr, fold_lr) = if same_lr || use_ext { (active[0].lr, false) } else { (1.0, true) };
        let can_fuse_all = self.ortho != MuonOrtho::Ns5
            && active.len() >= 2
            && !first_dev.is_cpu()
            && active.iter().all(|a| {
                a.mu.to_bits() == active[0].mu.to_bits()
                    && a.nesterov == active[0].nesterov
                    && a.cautious == active[0].cautious
                    && a.ps.iter().all(|p| p.device() == first_dev)
            })
            && check_aliasing(
                active.iter().flat_map(|a| {
                    a.ps.iter().copied().chain(a.bs.iter().copied()).chain(a.vs.iter().flatten().copied())
                }),
                active.iter().flat_map(|a| a.gs.iter().map(GradRef::as_tensor)),
            ) == (true, true);
        let fused_scales: Option<Vec<f32>> = can_fuse_all
            .then(|| {
                active
                    .iter()
                    .flat_map(|a| {
                        a.ps.iter().zip(&a.dws).map(move |(p, &dw)| {
                            let sc = scale_of(p, dw);
                            if fold_lr { (sc * a.lr).is_finite().then_some(sc * a.lr) } else { Some(sc) }
                        })
                    })
                    .collect()
            })
            .flatten();
        let make_cfg = |a: &Active<'_>, lr: f32| MuonStepCfg {
            mu: a.mu,
            nesterov: a.nesterov,
            cautious: a.cautious,
            lr,
            ortho: self.ortho,
            geo: self.geo,
            normuon,
        };
        let fallback_group =
            |a: &Active<'_>| muon_step_tensor_ops(&a.ps, &a.bs, &a.vs, &a.gs, &a.dws, make_cfg(a, a.lr));
        if let Some(scales) = fused_scales {
            let n = scales.len();
            let (mut ps, mut bs, mut dws, mut gr) =
                (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
            let mut vs = if normuon.is_some() { Vec::with_capacity(n) } else { Vec::new() };
            let mut lrs = if use_ext && !same_lr { Vec::with_capacity(n) } else { Vec::new() };
            for a in &active {
                ps.extend_from_slice(&a.ps);
                bs.extend_from_slice(&a.bs);
                dws.extend_from_slice(&a.dws);
                gr.extend(a.gs.iter().map(GradRef::as_tensor));
                if normuon.is_some() {
                    vs.extend(a.vs.iter().map(|v| v.expect("allocated")));
                }
                if use_ext && !same_lr {
                    lrs.extend(std::iter::repeat_n(a.lr, a.ps.len()));
                }
            }
            let cfg = make_cfg(&active[0], step_lr);
            axpby_many(&bs, &gr, cfg.mu, 1.0 - cfg.mu)?;
            let vs_opt = normuon.is_some().then_some(vs.as_slice());
            let lrs_opt = (!lrs.is_empty()).then_some(lrs.as_slice());
            if !muon_fused_with_scales(&ps, &bs, &gr, vs_opt, &scales, lrs_opt, &dws, cfg)? {
                for a in &active {
                    fallback_group(a)?;
                }
            }
            return Ok(());
        }
        for a in &active {
            let c = make_cfg(a, a.lr);
            if a.ps.iter().all(|p| p.device().is_cpu()) {
                muon_step_cpu(&a.ps, &a.bs, &a.vs, &a.gs, &a.dws, c)?;
                continue;
            }
            let gr: Vec<&Tensor> = a.gs.iter().map(GradRef::as_tensor).collect();
            axpby_many(&a.bs, &gr, c.mu, 1.0 - c.mu)?;
            let scales: Vec<f32> = a.ps.iter().zip(&a.dws).map(|(p, &dw)| scale_of(p, dw)).collect();
            let vs: Vec<&Tensor> = if normuon.is_some() {
                a.vs.iter().map(|v| v.expect("allocated")).collect()
            } else {
                Vec::new()
            };
            if !muon_fused_with_scales(
                &a.ps,
                &a.bs,
                &gr,
                normuon.is_some().then_some(vs.as_slice()),
                &scales,
                None,
                &a.dws,
                c,
            )? {
                fallback_group(a)?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct MuonStepCfg {
    mu: f32,
    nesterov: bool,
    cautious: bool,
    lr: f32,
    ortho: MuonOrtho,
    geo: MuonGeoMode,
    normuon: Option<NorMuonConfig>,
}

fn apply_dw_post(
    p: &Tensor,
    u: &Tensor,
    v: Option<&Tensor>,
    g: &Tensor,
    c: MuonStepCfg,
    via_axpby: bool,
) -> Result<()> {
    let mut o = muon_dw_polar_o_tensor(u)?;
    if let Some(cfg) = c.normuon {
        normuon_apply_inplace(&mut o, v.expect("allocated"), cfg)?;
    }
    if c.cautious {
        Ok(muon_cautious_apply_tensor(p, &o, g, c.lr)?)
    } else if via_axpby {
        axpby_many(&[p], &[&o], 1.0, -c.lr)
    } else {
        p.add_scaled_assign(&o, -c.lr)?;
        Ok(())
    }
}

fn apply_ortho_post(
    mat_ps: &[&Tensor],
    mat_us: &[Tensor],
    mat_vs: &[Option<&Tensor>],
    mat_gs: &[&Tensor],
    c: MuonStepCfg,
    can_par: bool,
) -> Result<()> {
    use rayon::prelude::*;
    if mat_ps.is_empty() {
        return Ok(());
    }
    let mut os = orthogonalize_many_geo(mat_us, c.ortho, c.geo)?;
    if let Some(cfg) = c.normuon {
        if can_par {
            folo_core::cpu::in_pool(|| {
                os.par_iter_mut().zip(mat_vs.par_iter()).try_for_each(|(o, v)| {
                    let _g = folo_core::no_grad();
                    normuon_apply_inplace(o, v.expect("allocated"), cfg)
                })
            })?;
        } else {
            for (o, v) in os.iter_mut().zip(mat_vs) {
                normuon_apply_inplace(o, v.expect("allocated"), cfg)?;
            }
        }
    }
    if c.cautious {
        if can_par {
            Ok(folo_core::cpu::in_pool(|| {
                mat_ps.par_iter().zip(os.par_iter()).zip(mat_gs.par_iter()).try_for_each(|((&p, o), &g)| {
                    let _g = folo_core::no_grad();
                    muon_cautious_apply_tensor(p, o, g, c.lr)
                })
            })?)
        } else {
            for ((&p, o), &g) in mat_ps.iter().zip(&os).zip(mat_gs) {
                muon_cautious_apply_tensor(p, o, g, c.lr)?;
            }
            Ok(())
        }
    } else {
        axpby_many(mat_ps, &os.iter().collect::<Vec<_>>(), 1.0, -c.lr)
    }
}

fn muon_step_cpu(
    ps: &[&Tensor],
    bs: &[&Tensor],
    vs: &[Option<&Tensor>],
    gs: &[GradRef<'_>],
    dws: &[bool],
    c: MuonStepCfg,
) -> Result<()> {
    use rayon::prelude::*;

    let one_minus_mu = 1.0 - c.mu;
    let (all_written_unique, grad_clean) = check_aliasing(
        ps.iter().copied().chain(bs.iter().copied()).chain(vs.iter().flatten().copied()),
        gs.iter().map(GradRef::as_tensor),
    );
    if !grad_clean {
        let gr: Vec<&Tensor> = gs.iter().map(GradRef::as_tensor).collect();
        axpby_many(bs, &gr, c.mu, one_minus_mu)?;
        return muon_step_tensor_ops(ps, bs, vs, gs, dws, c);
    }
    let is_fast = |i: usize| match vs.get(i).copied().flatten() {
        Some(v) => cpu_fast_disjoint(&[ps[i], bs[i], v], gs[i].as_tensor()),
        None => cpu_fast_disjoint(&[ps[i], bs[i]], gs[i].as_tensor()),
    };
    let total_numel: usize = ps.iter().map(|p| p.numel()).sum();
    let can_par =
        (0..ps.len()).all(is_fast) && total_numel >= PAR_THRESHOLD && ps.len() > 1 && all_written_unique;

    struct PreparedMat<'a> {
        p: &'a Tensor,
        u: Tensor,
        v: Option<&'a Tensor>,
        g: &'a Tensor,
    }

    let prepare_one = |i: usize| -> Result<Option<PreparedMat<'_>>> {
        let (p, b, v, g, dw) = (ps[i], bs[i], vs.get(i).copied().flatten(), gs[i].as_tensor(), dws[i]);
        if dw && c.normuon.is_none() && !c.cautious {
            let (rows, cols) = (p.dims()[0], p.numel() / p.dims()[0].max(1));
            g.with_f32_slice(|gs| {
                b.update_f32(|bs| {
                    p.update_f32(|ps| {
                        muon_dw_polar_fused_slice(ps, bs, gs, rows, cols, c.mu, c.nesterov, c.lr, NS_EPS)
                    })
                })
            })???;
            return Ok(None);
        }
        let u = if c.nesterov {
            let mut u_vec = vec![0.0f32; p.numel()];
            g.with_f32_slice(|gs| {
                b.update_f32(|bs| muon_momentum_nesterov_slice(bs, gs, &mut u_vec, c.mu))
            })??;
            Tensor::from_vec(u_vec, p.shape().clone())?
        } else {
            g.with_f32_slice(|gs| b.update_f32(|bs| axpby_slice(bs, gs, c.mu, one_minus_mu)))??;
            b.clone()
        };
        if dw {
            apply_dw_post(p, &u, v, g, c, true)?;
            return Ok(None);
        }
        Ok(Some(PreparedMat { p, u, v, g }))
    };

    let (mut mat_ps, mut mat_us) = (Vec::with_capacity(ps.len()), Vec::with_capacity(ps.len()));
    let mut mat_vs = if c.normuon.is_some() { Vec::with_capacity(ps.len()) } else { Vec::new() };
    let mut mat_gs = if c.cautious { Vec::with_capacity(ps.len()) } else { Vec::new() };
    macro_rules! push_mat {
        ($m:expr) => {{
            let m = $m;
            mat_ps.push(m.p);
            mat_us.push(m.u);
            if c.normuon.is_some() {
                mat_vs.push(m.v);
            }
            if c.cautious {
                mat_gs.push(m.g);
            }
        }};
    }
    if can_par {
        let prepared: Vec<Option<PreparedMat<'_>>> = folo_core::cpu::in_pool(|| {
            (0..ps.len())
                .into_par_iter()
                .map(|i| {
                    let _g = folo_core::no_grad();
                    prepare_one(i)
                })
                .collect::<Result<Vec<_>>>()
        })?;
        for m in prepared.into_iter().flatten() {
            push_mat!(m);
        }
    } else {
        for i in 0..ps.len() {
            if is_fast(i) {
                if let Some(m) = prepare_one(i)? {
                    push_mat!(m);
                }
            } else {
                axpby_many(&[bs[i]], &[gs[i].as_tensor()], c.mu, one_minus_mu)?;
                let vi = vs.get(i).copied().flatten();
                let v_slice: &[Option<&Tensor>] =
                    if c.normuon.is_some() { std::slice::from_ref(&vi) } else { &[] };
                muon_step_tensor_ops(
                    &[ps[i]],
                    &[bs[i]],
                    v_slice,
                    std::slice::from_ref(&gs[i]),
                    &[dws[i]],
                    c,
                )?;
            }
        }
    }
    apply_ortho_post(&mat_ps, &mat_us, &mat_vs, &mat_gs, c, can_par)
}

/// Per-channel Polar LMO direction `O` for a depthwise conv weight `[C, 1, kH, kW]`,
/// running tensor ops on all devices (zero host synchronisation on GPU).
fn muon_dw_polar_o_tensor(u: &Tensor) -> Result<Tensor> {
    let (rows, cols) = (u.dims()[0], u.numel() / u.dims()[0].max(1));
    if rows == 0 || cols == 0 {
        return Ok(u.clone());
    }
    let u_2d = u.contiguous()?.reshape([rows, cols])?;
    let max_abs = u_2d.abs()?.max([1], true)?;
    let one = max_abs.ones_like()?;
    let sc = max_abs.gt_scalar(BIG_THRESH)?.where_cond(&one.mul_scalar(DOWN_SCALE)?, &one)?;
    let us = u_2d.mul(&sc)?;
    let eps_s = sc.mul_scalar(NS_EPS)?;
    let denom = us.square()?.sum([1], true)?.sqrt()?.add(&eps_s)?;
    Ok(us.div(&denom)?.reshape(u.shape().clone())?)
}

fn muon_dw_step_tensor(p: &Tensor, u: &Tensor, lr: f32) -> Result<()> {
    let (rows, cols) = (p.dims()[0], p.numel() / p.dims()[0].max(1));
    if cpu_fast_disjoint(&[p], u) {
        u.with_f32_slice(|us| p.update_f32(|ps| muon_dw_polar_step_slice(ps, us, rows, cols, lr, NS_EPS)))??;
        return Ok(());
    }
    let u_cpu = u.to_device(Device::Cpu)?.to_vec::<f32>()?;
    let mut o_cpu = vec![0.0f32; u_cpu.len()];
    for r in 0..rows {
        let row = &u_cpu[r * cols..(r + 1) * cols];
        let sc_big =
            if row.iter().fold(0.0f32, |m, &v| m.max(v.abs())) > BIG_THRESH { DOWN_SCALE } else { 1.0 };
        let sq = row.iter().fold(0.0f32, |acc, &v| {
            let vs = if sc_big != 1.0 { v * sc_big } else { v };
            acc + vs * vs
        });
        let denom = sq.sqrt() + NS_EPS * sc_big;
        for (dst, &v) in o_cpu[r * cols..(r + 1) * cols].iter_mut().zip(row) {
            *dst = (if sc_big != 1.0 { v * sc_big } else { v }) / denom;
        }
    }
    p.add_scaled_assign(&Tensor::from_vec(o_cpu, p.shape().clone())?.to_device(p.device())?, -lr)?;
    Ok(())
}

fn muon_step_tensor_ops(
    ps: &[&Tensor],
    bs: &[&Tensor],
    vs: &[Option<&Tensor>],
    gs: &[GradRef<'_>],
    dws: &[bool],
    c: MuonStepCfg,
) -> Result<()> {
    // Snapshot any cautious gradient that aliases a writable parameter or NorMuon buffer
    // before the first in-place update modifies that storage.
    let cautious_snaps: Vec<Option<Tensor>> = if c.cautious {
        gs.iter()
            .map(|g| {
                let gt = g.as_tensor();
                let aliases_written =
                    ps.iter().any(|p| p.same_storage(gt)) || vs.iter().flatten().any(|v| v.same_storage(gt));
                if aliases_written { Ok(Some(gt.mul_scalar(1.0)?)) } else { Ok(None) }
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let us = if c.nesterov {
        let us =
            gs.iter().map(|x| x.as_tensor().mul_scalar(1.0 - c.mu)).collect::<folo_core::Result<Vec<_>>>()?;
        axpby_many(&us.iter().collect::<Vec<_>>(), bs, 1.0, c.mu)?;
        us
    } else {
        bs.iter().map(|b| b.mul_scalar(1.0)).collect::<folo_core::Result<Vec<_>>>()?
    };
    let (mut mat_ps, mut mat_us) = (Vec::new(), Vec::new());
    let mut mat_vs = Vec::new();
    let mut mat_gs = Vec::new();
    for (i, ((&p, u), &dw)) in ps.iter().zip(us).zip(dws).enumerate() {
        let v = vs.get(i).copied().flatten();
        let g = || cautious_snaps.get(i).and_then(Option::as_ref).unwrap_or_else(|| gs[i].as_tensor());
        if dw {
            if c.normuon.is_none() && !c.cautious {
                muon_dw_step_tensor(p, &u, c.lr)?;
            } else {
                apply_dw_post(p, &u, v, g(), c, false)?;
            }
        } else {
            mat_ps.push(p);
            mat_us.push(u);
            if c.normuon.is_some() {
                mat_vs.push(v);
            }
            if c.cautious {
                mat_gs.push(g());
            }
        }
    }
    apply_ortho_post(&mat_ps, &mat_us, &mat_vs, &mat_gs, c, false)
}

#[allow(clippy::too_many_arguments)]
fn muon_fused_with_scales(
    ps: &[&Tensor],
    bs: &[&Tensor],
    gs: &[&Tensor],
    vs: Option<&[&Tensor]>,
    scales: &[f32],
    lrs: Option<&[f32]>,
    dws: &[bool],
    c: MuonStepCfg,
) -> Result<bool> {
    if ps.iter().all(|p| p.device().is_cpu()) {
        return Ok(false);
    }
    let mut settings = if let Some(cs9) = c.ortho.cs9_schedule() {
        MuonSettings::from_cs9(c.mu, c.nesterov, cs9, NS_EPS, c.lr)
    } else {
        MuonSettings::from_schedule(c.mu, c.nesterov, c.ortho.schedule(), c.ortho.schatten4(), NS_EPS, c.lr)
    };
    if let Some(cfg) = c.normuon {
        settings = settings.with_normuon(cfg.beta2 as f32, cfg.eps as f32);
    }
    settings = settings.with_cautious(c.cautious);
    Ok(Tensor::muon_step_many_ext_(ps, bs, gs, vs, scales, lrs, dws, &settings)?)
}

fn axpby_many(ps: &[&Tensor], gs: &[&Tensor], a: f32, b: f32) -> Result<()> {
    use rayon::prelude::*;

    if ps.iter().any(|p| !p.device().is_cpu())
        && Tensor::optimizer_step_many_(ps, gs, &vec![Vec::new(); ps.len()], &OptimStep::Axpby { a, b })?
    {
        return Ok(());
    }
    if ps.len() > 1
        && ps.iter().map(|p| p.numel()).sum::<usize>() >= PAR_THRESHOLD
        && ps.iter().zip(gs).all(|(p, g)| cpu_fast_disjoint(&[p], g))
        && check_aliasing(ps.iter().copied(), gs.iter().copied()) == (true, true)
    {
        return folo_core::cpu::in_pool(|| {
            ps.par_iter().zip(gs.par_iter()).try_for_each(|(p, g)| -> Result<()> {
                let _g = folo_core::no_grad();
                g.with_f32_slice(|gs| p.update_f32(|ps| axpby_slice(ps, gs, a, b)))??;
                Ok(())
            })
        });
    }
    for (p, g) in ps.iter().zip(gs) {
        if cpu_fast_disjoint(&[p], g) {
            g.with_f32_slice(|gs| p.update_f32(|ps| axpby_slice(ps, gs, a, b)))??;
        } else {
            if a != 1.0 {
                p.mul_scalar_assign(a)?;
            }
            p.add_scaled_assign(g, b)?;
        }
    }
    Ok(())
}

impl Optimizer for MuSgd {
    fn kind(&self) -> OptimKind {
        OptimKind::MuSgd
    }

    fn groups(&self) -> &[ParamGroup] {
        self.sgd.groups()
    }

    fn groups_mut(&mut self) -> &mut [ParamGroup] {
        self.sgd.groups_mut()
    }

    fn step(&mut self, grads: &dyn GradSource) -> Result<()> {
        self.ensure_buffers()?;
        let f16_shadows = collect_f16_shadow_indices(self.sgd.groups(), grads);
        self.muon_step(grads)?;
        if self.weights.sgd == 1.0 {
            self.sgd.step_with_lr_scales(grads, None, false)?;
        } else {
            let scales: Vec<f64> = self
                .sgd
                .groups()
                .iter()
                .map(|g| if is_muon_group(&g.name) { self.weights.sgd } else { 1.0 })
                .collect();
            self.sgd.step_with_lr_scales(grads, Some(&scales), false)?;
        }
        refresh_f16_shadows(self.sgd.groups(), &f16_shadows)
    }

    fn step_count(&self) -> u64 {
        self.sgd.step_count()
    }

    fn contract(&self) -> OptimContract {
        let mut c = group_contract(self);
        c.musgd = (self.weights != MuSgdWeights::default()).then_some(self.weights);
        c.muon_ortho = (self.ortho != MuonOrtho::Ns5).then_some(self.ortho);
        c.muon_geo = (!self.geo.is_legacy()).then_some(self.geo);
        c.muon_norm = (!self.norm_mode.is_none()).then_some(self.norm_mode);
        if self.geo == MuonGeoMode::Geo {
            c.muon_depthwise = self
                .sgd
                .groups()
                .iter()
                .filter(|g| is_muon_group(&g.name))
                .flat_map(|g| {
                    g.params
                        .iter()
                        .enumerate()
                        .filter(|&(pi, (_, p))| Self::uses_muon(g, p) && g.is_depthwise(pi))
                        .map(|(_, (name, _))| name.clone())
                })
                .collect();
        }
        c
    }

    fn apply_contract(&mut self, c: &OptimContract) -> Result<()> {
        let weights = c.musgd.unwrap_or(self.weights);
        weights.validate().map_err(|e| Error::Load(format!("folo.optim: {e}")))?;
        let norm_mode = c.muon_norm.unwrap_or(MuonNormMode::None);
        norm_mode.validate().map_err(|e| Error::Load(format!("folo.optim: {e}")))?;
        apply_group_contract(self, c)?;
        (self.weights, self.ortho, self.geo, self.norm_mode) = (
            weights,
            c.muon_ortho.unwrap_or(MuonOrtho::Ns5),
            c.muon_geo.unwrap_or(MuonGeoMode::Legacy),
            norm_mode,
        );
        if self.geo == MuonGeoMode::Geo {
            let dw_set: HashSet<&str> = c.muon_depthwise.iter().map(String::as_str).collect();
            for g in self.sgd.groups_mut() {
                g.depthwise = if !dw_set.is_empty() && is_muon_group(&g.name) {
                    depthwise_mask(&g.params, |n| dw_set.contains(n))
                } else {
                    Vec::new()
                };
            }
        }
        self.ensure_buffers()
    }

    fn state_tensors(&self) -> Result<Vec<(String, Tensor)>> {
        let mut out = self.sgd.state_tensors()?;
        let mut append = |key: &str, buffers: &[Vec<Option<Tensor>>]| {
            for (gi, g) in self.sgd.groups().iter().enumerate() {
                for (pi, (name, _)) in g.params.iter().enumerate() {
                    if let Some(b) = &buffers[gi][pi] {
                        out.push((format!("{name}.{key}"), b.clone()));
                    }
                }
            }
        };
        append("muon_buffer", &self.muon);
        if !self.norm_mode.is_none() {
            append("normuon_v", &self.normuon_v);
        }
        Ok(out)
    }

    fn to_device(&mut self, device: Device) -> Result<()> {
        self.sgd.to_device(device)?;
        for t in self.muon.iter().chain(&self.normuon_v).flatten().flatten() {
            t.to_device_(device)?;
        }
        Ok(())
    }

    fn load_state(&mut self, step: u64, state: &HashMap<String, Tensor>) -> Result<()> {
        let groups = self.sgd.groups();
        let loaded = collect_state(
            groups,
            state,
            "MuSGD",
            &["muon_buffer"],
            |g, p| Self::uses_muon(g, p).then_some(p.dims()),
            |_| step > 0,
        )?;
        let loaded_normuon = if self.norm_mode.config().is_some() {
            collect_state(
                groups,
                state,
                "MuSGD NorMuon",
                &["normuon_v"],
                |g, p| Self::uses_muon(g, p).then(|| &p.dims()[..1]),
                |_| step > 0,
            )?
        } else {
            Vec::new()
        };
        self.sgd.load_state(step, state)?;
        self.muon = self.sgd.groups().iter().map(|g| vec![None; g.params.len()]).collect();
        self.normuon_v = self.sgd.groups().iter().map(|g| vec![None; g.params.len()]).collect();
        self.ensure_buffers()?;
        let _g = folo_core::no_grad();
        for (buffers, entries) in [(&self.muon, loaded), (&self.normuon_v, loaded_normuon)] {
            for (gi, pi, _, t) in entries {
                let b = buffers[gi][pi].as_ref().expect("allocated above");
                b.copy_from(&t.to_device(b.device())?)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dw_fallback_preserves_scalar_left_to_right_reduction_bits() {
        // Non-contiguous [1, 1, 3, 3] view forces the fallback path in muon_dw_step_tensor.
        let p = Tensor::zeros([1, 1, 3, 3]).transpose(2, 3).unwrap();
        let mut row = [2.0f32.powi(-12); 9];
        row[0] = 1.0;
        let u = Tensor::from_slice(&row, [1, 1, 3, 3]).unwrap();
        muon_dw_step_tensor(&p, &u, 1.0).unwrap();
        assert_eq!(p.to_vec::<f32>().unwrap()[0].to_bits(), 0xbf7f_fffe);
    }

    #[test]
    fn dw_geomuon_normuon_non_cautious_tensor_ops_path() {
        let mut rng = folo_core::rng::Rng::seed(1399);
        let init = Tensor::randn([4, 1, 3, 3], 0.0, 0.5, &mut rng);
        let p_fast = init.detach().requires_grad_();
        let p_nc_base = Tensor::zeros([4, 1, 3, 3]).transpose(2, 3).unwrap();
        {
            let _g = folo_core::no_grad();
            p_nc_base.copy_from(&init).unwrap();
        }
        let p_nc = p_nc_base.requires_grad_();
        assert!(!p_nc.is_contiguous());

        let mk = |p: &Tensor| {
            MuSgd::with_ortho_and_geo(
                vec![
                    ParamGroup::new("decay", vec![("dw".into(), p.clone())])
                        .lr(0.05)
                        .momentum(0.9)
                        .nesterov(true)
                        .cautious(false)
                        .with_depthwise(vec![true]),
                ],
                MuSgdWeights { muon: 0.5, sgd: 0.0 },
                MuonOrtho::Polar4,
                MuonGeoMode::Geo,
            )
            .unwrap()
            .with_normuon(0.95)
            .unwrap()
        };
        let (mut opt_fast, mut opt_nc) = (mk(&p_fast), mk(&p_nc));
        for _ in 0..2 {
            let g = Tensor::randn([4, 1, 3, 3], 0.0, 0.3, &mut rng);
            let (mut gf, mut gnc) = (folo_core::Grads::default(), folo_core::Grads::default());
            gf.insert(&p_fast, g.clone());
            gnc.insert(&p_nc, g);
            opt_fast.step(&gf).unwrap();
            opt_nc.step(&gnc).unwrap();
        }
        for (a, b) in p_nc.to_vec::<f32>().unwrap().iter().zip(p_fast.to_vec::<f32>().unwrap()).chain(
            opt_nc
                .normuon_buffer(0, 0)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .zip(opt_fast.normuon_buffer(0, 0).unwrap().to_vec::<f32>().unwrap()),
        ) {
            assert!(a.is_finite() && (a - b).abs() <= 1e-6, "non-contig mismatch: {a} vs {b}");
        }

        // Also exercise the !grad_clean -> muon_step_tensor_ops path with aliased gradient storage.
        let p_alias = init.detach().requires_grad_();
        let mut opt_alias = mk(&p_alias);
        let mut ga = folo_core::Grads::default();
        ga.insert(&p_alias, p_alias.detach());
        opt_alias.step(&ga).unwrap();
        assert!(p_alias.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
        assert!(
            opt_alias.normuon_buffer(0, 0).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite())
        );
    }
}
