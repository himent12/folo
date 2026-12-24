//! MuSGD's Muon half on the GPU ([`muon_step_many`]): Nesterov mix, Frobenius normalisation, odd-quintic
//! Newton–Schulz / Polar-FOLO / `Polar3-CS9` orthogonalisation, optional NorMuon row-wise second-moment
//! normalisation, optional Cautious update masking, and parameter update in grouped `vec4` GEMMs.

mod post;
mod shader;

use std::ops::Range;

use super::check_buf;
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::pipeline::{Params, Spec};

pub(crate) use shader::{DEFS, many_def_for};

pub(super) const MANY: usize = super::optim::MANY;
pub(super) const STRIDE: usize = 8;
/// Maximum polynomial steps a single [`MuonSettings`] holds (mirrors `folo_core::backend::MAX_MUON_STEPS`).
pub const MAX_STEPS: usize = 8;
const MIN_BINDINGS: usize = 5;

#[inline]
const fn align4(n: usize) -> usize {
    (n + 3) & !3
}

fn u32_lim(v: u64, msg: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| GpuError::Limit(msg.into()))
}

/// One matrix of [`muon_step_many`].
#[derive(Clone, Copy, Debug)]
pub struct MuonMatrix<'a> {
    /// Parameter `p` (`rows · cols` f32), updated in place.
    pub p: &'a wgpu::Buffer,
    /// Momentum buffer `m` (`rows · cols` f32, already updated this step).
    pub m: &'a wgpu::Buffer,
    /// Gradient `g` (`rows · cols` f32).
    pub g: &'a wgpu::Buffer,
    /// Optional NorMuon per-row second-moment EMA buffer `v` (`rows` f32), updated in place when NorMuon is enabled.
    pub v: Option<&'a wgpu::Buffer>,
    /// Rows (first dimension).
    pub rows: usize,
    /// Columns (product of remaining dimensions).
    pub cols: usize,
    /// Factor of the orthogonalised direction (`folo_nn::optim::muon_scale`).
    pub scale: f32,
    /// Optional per-matrix learning rate override (`None` uses [`MuonSettings::lr`]).
    pub lr: Option<f32>,
    /// Exact zero-GEMM per-channel Polar LMO (depthwise convs).
    pub depthwise: bool,
}

/// The settings of [`muon_step_many`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuonSettings {
    /// Momentum `μ`.
    pub momentum: f32,
    /// `u = (g · (1 − μ)) · 1 + m · μ` when set, else `u = m`.
    pub nesterov: bool,
    /// Per-step odd-quintic coefficients `(a_k, b_k, c_k)` for `k < steps`.
    pub step_coeffs: [(f32, f32, f32); MAX_STEPS],
    /// Per-step Completed-Square degree-9 coefficients `(gamma, delta, eta, xi, c4)` for `k < steps`.
    pub cs9_coeffs: [(f32, f32, f32, f32, f32); MAX_STEPS],
    /// Use Completed-Square degree-9 polynomial + step-0 Schatten-8 (`Polar3-CS9`).
    pub cs9: bool,
    /// Polynomial steps (`<= MAX_STEPS`).
    pub steps: usize,
    /// Zero-extra-GEMM step-0 Schatten-4 spectral rescaling.
    pub schatten4: bool,
    /// Added to the Frobenius norm before division.
    pub eps: f32,
    /// Learning rate: `p = p · 1 + O · (−lr)`.
    pub lr: f32,
    /// Optional NorMuon per-row second-moment EMA decay `beta2` in `[0, 1)`.
    pub normuon_beta2: Option<f32>,
    /// Numerical stability constant `eps > 0` for NorMuon (`sqrt(v + normuon_eps)` and `||O_hat||_F + normuon_eps`).
    pub normuon_eps: f32,
    /// Cautious sign-agreement update masking (`same_sign(O, g)` with `n / max(active, 1)` rescaling).
    pub cautious: bool,
}

impl MuonSettings {
    /// Uniform coefficients `(a, b, c)` repeated for `steps` steps (no Schatten-4 rescaling).
    pub fn uniform(
        momentum: f32,
        nesterov: bool,
        coeffs: (f32, f32, f32),
        steps: usize,
        eps: f32,
        lr: f32,
    ) -> Self {
        Self {
            momentum,
            nesterov,
            step_coeffs: [coeffs; MAX_STEPS],
            cs9_coeffs: [(0.0, 0.0, 0.0, 0.0, 0.0); MAX_STEPS],
            cs9: false,
            steps,
            schatten4: false,
            eps,
            lr,
            normuon_beta2: None,
            normuon_eps: 1e-10,
            cautious: false,
        }
    }
}

/// Tile configuration of `muon_gemm` (`BM × BN` output tile, `TM × TN` per thread, K-tile depth `DEPTH`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MuonTile {
    pub bm: u32,
    pub bn: u32,
    pub tm: u32,
    pub tn: u32,
    pub depth: u32,
}

impl MuonTile {
    const SQ32_D32: Self = Self { bm: 32, bn: 32, tm: 4, tn: 4, depth: 32 };
    const SQ64_D16: Self = Self { bm: 64, bn: 64, tm: 4, tn: 4, depth: 16 };
    const UP64X128_D16: Self = Self { bm: 64, bn: 128, tm: 4, tn: 8, depth: 16 };

    #[inline]
    pub(crate) const fn threads(self) -> u32 {
        (self.bm / self.tm) * (self.bn / self.tn)
    }

    #[inline]
    pub(crate) const fn workgroup_bytes(self, dbuf: bool) -> u32 {
        (if dbuf { 2 } else { 1 }) * self.depth * (self.bm + self.bn) * 4 + (13 * 4_u32).next_multiple_of(16)
    }

    pub(crate) fn valid(self, mode: u32) -> bool {
        match mode {
            0 | 1 => self == Self::SQ32_D32,
            2 => matches!(self, Self::SQ64_D16 | Self::UP64X128_D16),
            _ => false,
        }
    }
}

/// Validates `muon_gemm` specialisation constants for precompile (`bounds.rs`).
pub(crate) fn gemm_fits(spec: &Spec) -> bool {
    let mode = spec.get_u32("MODE", 0);
    let tile = MuonTile {
        bm: spec.get_u32("BM", 64),
        bn: spec.get_u32("BN", 64),
        tm: spec.get_u32("TM", 4),
        tn: spec.get_u32("TN", 4),
        depth: spec.get_u32("DEPTH", 16),
    };
    if !tile.valid(mode) {
        return false;
    }
    let (s4, s8, diag_bias, inplace_sr) =
        (spec.get_bool("S4"), spec.get_bool("S8"), spec.get_bool("DIAG_BIAS"), spec.get_bool("INPLACE_SR"));
    let extra = s8 || diag_bias || inplace_sr;
    !(s4 && s8 || (mode == 0 && (s4 || extra)) || (mode == 2 && extra))
}

fn pick_tiles(items: &[&MuonMatrix<'_>]) -> (MuonTile, MuonTile) {
    let max_r = items.iter().map(|it| it.rows.min(it.cols)).max().unwrap_or(0);
    (MuonTile::SQ32_D32, if max_r <= 256 { MuonTile::SQ64_D16 } else { MuonTile::UP64X128_D16 })
}

/// Runs the Muon update over `items`. Returns `Ok(false)` (writing nothing) when the device lacks bindings
/// or binding size for the workspace.
pub fn muon_step_many(ctx: &GpuContext, items: &[MuonMatrix<'_>], s: &MuonSettings) -> Result<bool> {
    let caps = ctx.caps();
    muon_step_within(
        ctx,
        items,
        s,
        caps.max_buffer_size.min(caps.max_storage_buffer_binding_size),
        caps.max_storage_buffers as usize,
    )
}

pub(crate) fn muon_step_within(
    ctx: &GpuContext,
    items: &[MuonMatrix<'_>],
    s: &MuonSettings,
    max_bytes: u64,
    bindings: usize,
) -> Result<bool> {
    if s.steps > MAX_STEPS {
        return Err(GpuError::Shape(format!("muon: steps {} exceeds maximum {MAX_STEPS}", s.steps)));
    }
    if let Some(b2) = s.normuon_beta2
        && (!b2.is_finite()
            || !(0.0..1.0).contains(&b2)
            || !s.normuon_eps.is_finite()
            || s.normuon_eps <= 0.0)
    {
        return Err(GpuError::Shape(format!(
            "muon: invalid normuon settings beta2={b2}, eps={}",
            s.normuon_eps
        )));
    }
    for it in items {
        for (b, what) in [(it.p, "muon param"), (it.m, "muon momentum"), (it.g, "muon gradient")] {
            check_buf(b, it.rows * it.cols, DType::F32, what)?;
        }
        if s.normuon_beta2.is_some() {
            let v = it.v.ok_or_else(|| GpuError::Shape("muon: normuon enabled without v buffer".into()))?;
            check_buf(v, it.rows, DType::F32, "muon normuon_v")?;
        }
    }
    let items: Vec<&MuonMatrix<'_>> = items.iter().filter(|it| it.rows * it.cols > 0).collect();
    if items.is_empty() {
        return Ok(true);
    }
    if bindings < MIN_BINDINGS {
        return Ok(false);
    }
    let (dw_items, mat_items): (Vec<&MuonMatrix<'_>>, Vec<&MuonMatrix<'_>>) =
        items.into_iter().partition(|it| it.depthwise);
    let dw_fits = dw_items.len() as u64 * 16 <= max_bytes
        && dw_items.iter().all(|it| {
            u32::try_from(it.rows).is_ok()
                && u32::try_from(it.cols).is_ok()
                && it.rows.checked_mul(it.cols).and_then(|n| u32::try_from(n).ok()).is_some()
        });
    if !dw_fits {
        return Ok(false);
    }
    let has_per_lr = mat_items.iter().any(|it| it.lr.is_some_and(|lr| lr.to_bits() != s.lr.to_bits()));
    let tbl_words = if s.normuon_beta2.is_some() || s.cautious || has_per_lr {
        STRIDE as u64 + 5
    } else {
        STRIDE as u64 + 2
    };
    let shapes: Vec<(usize, usize)> = mat_items.iter().map(|it| (it.rows, it.cols)).collect();
    let Some(groups) = partition_with(&shapes, max_bytes, tbl_words) else { return Ok(false) };
    if !dw_items.is_empty() {
        run_dw_group(ctx, &dw_items, s, bindings)?;
    }
    for g in groups {
        run_group(ctx, &mat_items[g], s, bindings)?;
    }
    Ok(true)
}

/// Appends total logical workgroups at word 3, `tail_words` after word 3, per-item starting workgroups at
/// `16..` (from `wg_elems`), and logical element counts at `32..` (from `counts`).
fn pack_chunk_params(
    base: Params,
    tail: &[u32],
    wg_elems: &[u64],
    counts: &[usize],
    msg: &str,
) -> Result<(Params, u64)> {
    let mut starts = Vec::with_capacity(wg_elems.len());
    let mut start = 0u64;
    for &e in wg_elems {
        starts.push(u32_lim(start, msg)?);
        start += e.div_ceil(256);
    }
    let mut p = base.at(3).u(u32_lim(start, msg)?);
    for &w in tail {
        p = p.u(w);
    }
    p = p.at(16);
    for st in starts {
        p = p.u(st);
    }
    p = p.at(32);
    for &c in counts {
        p = p.uz(c)?;
    }
    Ok((p, start))
}

/// Packs and dispatches `items` in chunks of `j_max` over a multi-tensor Muon kernel.
fn dispatch_many_chunks<'a>(
    ctx: &GpuContext,
    (name, j_max, nesterov, per_lr, tail, msg): (&'static str, usize, Option<bool>, bool, &[u32], &str),
    items: &[&MuonMatrix<'a>],
    mut base_for: impl FnMut(usize) -> Result<Params>,
    mut dims_for: impl FnMut(&MuonMatrix<'a>) -> (u64, usize),
    mut push_bufs: impl FnMut(&[&MuonMatrix<'a>], &mut Vec<&'a wgpu::Buffer>),
) -> Result<()> {
    for (ci, chunk) in items.chunks(j_max).enumerate() {
        let mut sp = Spec::new().u32("J", chunk.len() as u32);
        if let Some(n) = nesterov {
            sp = sp.bool("NESTEROV", n);
        }
        if per_lr {
            sp = sp.bool("PER_LR", true);
        }
        let k = ctx.kernel(shader::many_def(name, chunk.len()), sp)?;
        let (wg_e, cnts): (Vec<_>, Vec<_>) = chunk.iter().map(|it| dims_for(it)).unzip();
        let (p, start) = pack_chunk_params(base_for(ci * j_max)?, tail, &wg_e, &cnts, msg)?;
        let mut bufs = Vec::new();
        push_bufs(chunk, &mut bufs);
        ctx.dispatch(&k, &bufs, &p, ctx.grid_1d(start * 256, 256)?)?;
    }
    Ok(())
}

fn run_dw_group(
    ctx: &GpuContext,
    items: &[&MuonMatrix<'_>],
    s: &MuonSettings,
    bindings: usize,
) -> Result<()> {
    let has_per_lr = items.iter().any(|it| it.lr.is_some_and(|lr| lr.to_bits() != s.lr.to_bits()));
    let has_norm = s.normuon_beta2.is_some();
    let use_ext = has_norm || s.cautious;
    let mut table: Vec<u32> = Vec::with_capacity(items.len() * 4);
    for it in items {
        let neg_lr = if use_ext || has_per_lr { (-it.lr.unwrap_or(s.lr)).to_bits() } else { 0u32 };
        for v in [it.rows as u64, it.cols as u64, u64::from(it.scale.to_bits()), u64::from(neg_lr)] {
            table.push(u32_lim(v, "muon: dw too large")?);
        }
    }
    let tbuf = ctx.upload(bytemuck::cast_slice(&table))?;
    if !use_ext {
        let j_dw = MANY.min((bindings - 1) / 3).max(1);
        return dispatch_many_chunks(
            ctx,
            (
                "muon_dw_lmo",
                j_dw,
                Some(s.nesterov),
                has_per_lr,
                &[s.eps.to_bits(), (-s.lr).to_bits()],
                "muon: dw too large",
            ),
            items,
            |off| Ok(Params::new().uz(off)?.f(s.momentum).f(1.0 - s.momentum)),
            |it| (it.rows as u64, it.rows),
            |chunk, bufs| {
                chunk.iter().for_each(|it| bufs.extend([it.p, it.g, it.m]));
                bufs.push(tbuf.raw());
            },
        );
    }
    let (name, per_item_b) = if has_norm { ("muon_dw_lmo_norm", 4) } else { ("muon_dw_lmo_caut", 3) };
    let j_dw = MANY.min((bindings - 1) / per_item_b).max(1);
    let beta2 = s.normuon_beta2.unwrap_or(0.0);
    for (ci, chunk) in items.chunks(j_dw).enumerate() {
        let mut sp = Spec::new().u32("J", chunk.len() as u32).bool("NESTEROV", s.nesterov);
        if has_norm {
            sp = sp.bool("CAUTIOUS", s.cautious);
        }
        let k = ctx.kernel(shader::many_def(name, chunk.len()), sp)?;
        let p = Params::new()
            .uz(ci * j_dw)?
            .f(s.momentum)
            .f(1.0 - s.momentum)
            .f(s.eps)
            .f(beta2)
            .f(1.0 - beta2)
            .f(s.normuon_eps)
            .f(f32::NAN);
        let mut bufs = Vec::with_capacity(chunk.len() * per_item_b + 1);
        for it in chunk {
            bufs.extend([it.p, it.g, it.m]);
            if has_norm {
                bufs.push(it.v.expect("validated"));
            }
        }
        bufs.push(tbuf.raw());
        ctx.dispatch(&k, &bufs, &p, [chunk.len() as u32, 1, 1])?;
    }
    Ok(())
}

#[cfg(test)]
fn partition(shapes: &[(usize, usize)], max_bytes: u64) -> Option<Vec<Range<usize>>> {
    partition_with(shapes, max_bytes, STRIDE as u64 + 2)
}

fn partition_with(shapes: &[(usize, usize)], max_bytes: u64, tbl_words: u64) -> Option<Vec<Range<usize>>> {
    let cap = (max_bytes / 4).min(u64::from(u32::MAX));
    let mut groups = Vec::new();
    let (mut start, mut sum) = (0, [0u64; 4]);
    for (i, &(rows, cols)) in shapes.iter().enumerate() {
        let (r, c) = (rows.min(cols), rows.max(cols));
        let (n, n_sq) =
            ((r as u64).checked_mul(align4(c) as u64)?, (r as u64).checked_mul(align4(r) as u64)?);
        let need = [n, n_sq, n.div_ceil(256).checked_mul(2)?, tbl_words];
        if need.iter().any(|&v| v > cap) {
            return None;
        }
        if sum.iter().zip(&need).any(|(s, v)| s + v > cap) {
            groups.push(start..i);
            (start, sum) = (i, [0; 4]);
        }
        for (s, v) in sum.iter_mut().zip(need) {
            *s += v;
        }
    }
    if start < shapes.len() {
        groups.push(start..shapes.len());
    }
    Some(groups)
}

fn grouped_spec(mode: u32, t: MuonTile, dbuf: bool, s4: bool, extra: &[&'static str]) -> Spec {
    let mut sp = Spec::new()
        .u32("MODE", mode)
        .u32("BM", t.bm)
        .u32("BN", t.bn)
        .u32("TM", t.tm)
        .u32("TN", t.tn)
        .u32("DEPTH", t.depth)
        .bool("DBUF", dbuf)
        .bool("S4", s4);
    for &flag in extra {
        sp = sp.bool(flag, true);
    }
    sp
}

fn run_group(ctx: &GpuContext, items: &[&MuonMatrix<'_>], s: &MuonSettings, bindings: usize) -> Result<()> {
    let (j_gather, j_apply) = (MANY.min((bindings - 3) / 2), MANY.min(bindings - 2));
    // Longest-K-first (LPT) ordering so high-K matrices start at workgroup 0.
    let mut ordered = items.to_vec();
    ordered.sort_by(|a, b| {
        let ((ra, ca), (rb, cb)) =
            ((a.rows.min(a.cols), a.rows.max(a.cols)), (b.rows.min(b.cols), b.rows.max(b.cols)));
        cb.cmp(&ca).then_with(|| rb.cmp(&ra))
    });
    let items = ordered.as_slice();
    let (tile_sq, tile_up) = pick_tiles(items);
    let max_wg_bytes = ctx.caps().max_workgroup_storage;
    let (dbuf_sq, dbuf_up) =
        (tile_sq.workgroup_bytes(true) <= max_wg_bytes, tile_up.workgroup_bytes(true) <= max_wg_bytes);

    let count = items.len();
    let has_norm = s.normuon_beta2.is_some();
    let has_per_lr = items.iter().any(|it| it.lr.is_some_and(|lr| lr.to_bits() != s.lr.to_bits()));
    let has_ext_tbl = has_norm || s.cautious || has_per_lr;
    let tbl_stride = if has_ext_tbl { STRIDE + 5 } else { STRIDE + 2 };
    let mut table: Vec<u32> = Vec::with_capacity(count * tbl_stride);
    let (mut off, mut off_sq, mut wg, mut t_sq, mut t_up) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for it in items {
        let (r, c) = (it.rows.min(it.cols), it.rows.max(it.cols));
        let (ld_r, ld_c) = (align4(r) as u64, align4(c) as u64);
        let tr_sq = r.div_ceil(tile_sq.bm as usize) as u64;
        for v in [r as u64, c as u64, u64::from(it.rows > it.cols), off, off_sq, wg, t_sq, t_up] {
            table.push(u32_lim(v, "muon: matrices too large")?);
        }
        let n_pad = r as u64 * ld_c;
        off += n_pad;
        off_sq += r as u64 * ld_r;
        wg += n_pad.div_ceil(256);
        t_sq += tr_sq * (tr_sq + 1) / 2;
        t_up += r.div_ceil(tile_up.bm as usize) as u64 * c.div_ceil(tile_up.bn as usize) as u64;
    }
    for v in [off, off_sq, wg * 2, t_sq, t_up] {
        u32_lim(v, "muon: matrices too large")?;
    }
    table.extend(items.iter().map(|it| it.scale.to_bits()));
    table.resize(count * (STRIDE + 2), 1.0f32.to_bits());
    let (mut total_rows, mut total_rwg) = (0u64, 0u64);
    if has_ext_tbl {
        table.extend(items.iter().map(|it| (-it.lr.unwrap_or(s.lr)).to_bits()));
        for it in items {
            table.push(u32_lim(total_rows, "muon: matrices too large")?);
            total_rows += it.rows as u64;
        }
        for it in items {
            table.push(u32_lim(total_rwg, "muon: matrices too large")?);
            total_rwg += if it.rows > it.cols { it.rows.div_ceil(256) as u64 } else { it.rows as u64 };
        }
        u32_lim(total_rows, "muon: matrices too large")?;
        u32_lim(total_rwg, "muon: matrices too large")?;
    }
    let tbuf = ctx.upload(bytemuck::cast_slice(&table))?;
    let active_buf = if s.cautious {
        let ab = ctx.alloc(DType::F32.bytes(count))?;
        ctx.clear(ab.raw(), (count * 4) as u64);
        Some(ab)
    } else {
        None
    };
    let (xa, xb) = (ctx.alloc(DType::F32.bytes(off as usize))?, ctx.alloc(DType::F32.bytes(off as usize))?);
    let (am, bm) =
        (ctx.alloc(DType::F32.bytes(off_sq as usize))?, ctx.alloc(DType::F32.bytes(off_sq as usize))?);
    let (part, den) =
        (ctx.alloc(DType::F32.bytes(wg as usize * 2))?, ctx.alloc(DType::F32.bytes(count * 2))?);
    let (x0, x1) = (xa.raw(), xb.raw());

    dispatch_many_chunks(
        ctx,
        (
            "muon_gather",
            j_gather,
            Some(s.nesterov),
            false,
            &[u32::from(s.schatten4 || s.cs9)],
            "muon: matrices too large",
        ),
        items,
        |off| Ok(Params::new().uz(off)?.f(s.momentum).f(1.0 - s.momentum)),
        |it| ((it.rows.min(it.cols) * align4(it.rows.max(it.cols))) as u64, it.rows * it.cols),
        |chunk, bufs| {
            chunk.iter().for_each(|it| bufs.extend([it.g, it.m]));
            bufs.extend([x0, part.raw(), tbuf.raw()]);
        },
    )?;
    let count_grid = ctx.grid_1d(count as u64 * 256, 256)?;
    let k = ctx.kernel(&shader::NORM, Spec::new())?;
    ctx.dispatch(&k, &[part.raw(), den.raw(), tbuf.raw()], &Params::new().uz(count)?.f(s.eps), count_grid)?;
    let k = ctx.kernel(&shader::DIVIDE, Spec::new())?;
    ctx.dispatch(
        &k,
        &[x0, den.raw(), tbuf.raw()],
        &Params::new().uz(count)?.u(wg as u32),
        ctx.grid_1d(wg * 256, 256)?,
    )?;

    let grp = |mode, t, dbuf, s4, ex: &[&'static str]| {
        ctx.kernel(&shader::GROUPED, grouped_spec(mode, t, dbuf, s4, ex))
    };
    let (gram, poly, update) = (
        grp(0, tile_sq, dbuf_sq, false, &[])?,
        grp(1, tile_sq, dbuf_sq, false, &[])?,
        grp(2, tile_up, dbuf_up, false, &[])?,
    );
    let sq_grid = ctx.grid_1d(t_sq * u64::from(tile_sq.threads()), tile_sq.threads())?;
    let up_grid = ctx.grid_1d(t_up * u64::from(tile_up.threads()), tile_up.threads())?;
    let pg = |a, b, c, t: u64| Params::new().uz(count).map(|p| p.f(a).f(b).f(c).u(t as u32));
    let run_g = |k: &crate::pipeline::Kernel, bufs: [&wgpu::Buffer; 4], p: &Params, grid| {
        ctx.dispatch(k, &[bufs[0], bufs[1], bufs[2], bufs[3], tbuf.raw()], p, grid)
    };
    let (mut cur, mut next, ar, br) = (x0, x1, am.raw(), bm.raw());
    if s.cs9 {
        let poly_s = grp(1, tile_sq, dbuf_sq, false, &["DIAG_BIAS"])?;
        let poly_q_s8 = grp(1, tile_sq, dbuf_sq, false, &["S8", "INPLACE_SR"])?;
        let poly_q = grp(1, tile_sq, dbuf_sq, false, &["INPLACE_SR"])?;
        let update_s4 = grp(2, tile_up, dbuf_up, true, &[])?;
        let s8_k = ctx.kernel(&shader::S8_FORM_S0, Spec::new())?;
        for step in 0..s.steps {
            let (gamma, delta, eta, xi, c4) = s.cs9_coeffs[step];
            run_g(&gram, [cur, cur, cur, ar], &pg(0.0, 0.0, 0.0, t_sq)?, sq_grid)?;
            if step == 0 {
                run_g(&poly, [ar, ar, ar, br], &pg(0.0, 0.0, 1.0, t_sq)?, sq_grid)?;
                ctx.dispatch(
                    &s8_k,
                    &[ar, br, den.raw(), tbuf.raw()],
                    &Params::new().uz(count)?.f(s.eps).f(gamma).f(delta),
                    count_grid,
                )?;
            } else {
                run_g(&poly_s, [ar, ar, ar, br], &pg(delta, gamma, 1.0, t_sq)?, sq_grid)?;
            }
            let (pq, up_k) = if step == 0 { (&poly_q_s8, &update_s4) } else { (&poly_q, &update) };
            run_g(pq, [br, br, ctx.dummy(), ar], &pg(0.0, eta, c4, t_sq)?, sq_grid)?;
            run_g(up_k, [ar, cur, cur, next], &pg(xi, 0.0, 0.0, t_up)?, up_grid)?;
            std::mem::swap(&mut cur, &mut next);
        }
    } else {
        for step in 0..s.steps {
            let (a, b, c) = s.step_coeffs[step];
            let (p_sq, p_up) = (pg(a, b, c, t_sq)?, pg(a, b, c, t_up)?);
            run_g(&gram, [cur, cur, cur, ar], &p_sq, sq_grid)?;
            let (pk, uk) = if step == 0 && s.schatten4 {
                let s4_k = ctx.kernel(&shader::S4_NORM, Spec::new())?;
                ctx.dispatch(
                    &s4_k,
                    &[ar, den.raw(), tbuf.raw()],
                    &Params::new().uz(count)?.f(s.eps),
                    count_grid,
                )?;
                (grp(1, tile_sq, dbuf_sq, true, &[])?, grp(2, tile_up, dbuf_up, true, &[])?)
            } else {
                (poly.clone(), update.clone())
            };
            run_g(&pk, [ar, ar, ar, br], &p_sq, sq_grid)?;
            run_g(&uk, [br, cur, cur, next], &p_up, up_grid)?;
            std::mem::swap(&mut cur, &mut next);
        }
    }
    if let Some(beta2) = s.normuon_beta2 {
        let rsq = ctx.alloc(DType::F32.bytes(total_rows as usize))?;
        let rscale = ctx.alloc(DType::F32.bytes(total_rows as usize))?;
        let k_rowsq = ctx.kernel(&post::NORMUON_ROWSQ, Spec::new())?;
        ctx.dispatch(
            &k_rowsq,
            &[cur, rsq.raw(), tbuf.raw()],
            &Params::new().uz(count)?.u(total_rwg as u32),
            ctx.grid_1d(total_rwg * 256, 256)?,
        )?;
        let j_nm = MANY.min(bindings - 3);
        for (ci, chunk) in items.chunks(j_nm).enumerate() {
            let k_upd = ctx.kernel(
                shader::many_def("muon_normuon_update", chunk.len()),
                Spec::new().u32("J", chunk.len() as u32),
            )?;
            let p = Params::new().uz(ci * j_nm)?.uz(count)?.f(beta2).f(1.0 - beta2).f(s.normuon_eps);
            let mut bufs = Vec::with_capacity(chunk.len() + 3);
            bufs.extend(chunk.iter().map(|it| it.v.expect("validated")));
            bufs.extend([rsq.raw(), rscale.raw(), tbuf.raw()]);
            ctx.dispatch(&k_upd, &bufs, &p, [chunk.len() as u32, 1, 1])?;
        }
        if let Some(ab) = active_buf.as_ref() {
            let j_cc = MANY.min(bindings - 4);
            dispatch_many_chunks(
                ctx,
                ("muon_cautious_count_norm", j_cc, None, false, &[], "muon: matrices too large"),
                items,
                |off| Ok(Params::new().uz(off)?.uz(count)?.f(f32::NAN)),
                |it| ((it.rows * it.cols) as u64, it.rows * it.cols),
                |chunk, bufs| {
                    bufs.extend(chunk.iter().map(|it| it.g).chain([cur, ab.raw(), rscale.raw(), tbuf.raw()]));
                },
            )?;
            let j_ac = MANY.min(bindings - 3);
            return dispatch_many_chunks(
                ctx,
                ("muon_apply_cautious", j_ac, None, false, &[], "muon: matrices too large"),
                items,
                |off| Params::new().uz(off)?.uz(count),
                |it| ((it.rows * it.cols) as u64, it.rows * it.cols),
                |chunk, bufs| bufs.extend(chunk.iter().map(|it| it.p).chain([cur, ab.raw(), tbuf.raw()])),
            );
        }
        let j_an = MANY.min(bindings - 3);
        return dispatch_many_chunks(
            ctx,
            ("muon_apply_norm", j_an, None, false, &[], "muon: matrices too large"),
            items,
            |off| Params::new().uz(off)?.uz(count),
            |it| ((it.rows * it.cols) as u64, it.rows * it.cols),
            |chunk, bufs| bufs.extend(chunk.iter().map(|it| it.p).chain([cur, rscale.raw(), tbuf.raw()])),
        );
    }
    if let Some(ab) = active_buf.as_ref() {
        let j_cc = MANY.min(bindings - 3);
        dispatch_many_chunks(
            ctx,
            ("muon_cautious_count", j_cc, None, false, &[], "muon: matrices too large"),
            items,
            |off| Ok(Params::new().uz(off)?.uz(count)?.f(f32::NAN)),
            |it| ((it.rows * it.cols) as u64, it.rows * it.cols),
            |chunk, bufs| bufs.extend(chunk.iter().map(|it| it.g).chain([cur, ab.raw(), tbuf.raw()])),
        )?;
        let j_ac = MANY.min(bindings - 3);
        return dispatch_many_chunks(
            ctx,
            ("muon_apply_cautious", j_ac, None, false, &[], "muon: matrices too large"),
            items,
            |off| Params::new().uz(off)?.uz(count),
            |it| ((it.rows * it.cols) as u64, it.rows * it.cols),
            |chunk, bufs| bufs.extend(chunk.iter().map(|it| it.p).chain([cur, ab.raw(), tbuf.raw()])),
        );
    }
    dispatch_many_chunks(
        ctx,
        ("muon_apply", j_apply, None, has_per_lr, &[0], "muon: matrices too large"),
        items,
        |off| Params::new().uz(off)?.f(-s.lr).uz(count),
        |it| ((it.rows * it.cols) as u64, it.rows * it.cols),
        |chunk, bufs| bufs.extend(chunk.iter().map(|it| it.p).chain([cur, tbuf.raw()])),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(shapes: &[(usize, usize)]) -> [u64; 4] {
        let mut sum = [0u64; 4];
        for &(rows, cols) in shapes {
            let (r, c) = (rows.min(cols), rows.max(cols));
            let (n, n_sq) = ((r * align4(c)) as u64, (r * align4(r)) as u64);
            for (s, v) in sum.iter_mut().zip([n, n_sq, n.div_ceil(256) * 2, STRIDE as u64 + 2]) {
                *s += v;
            }
        }
        sum
    }

    #[test]
    fn partition_fits_the_limit() {
        let shapes = [(16, 27), (130, 40), (200, 63), (1, 5), (5, 1), (96, 96), (3, 9), (40, 30), (64, 64)];
        let total_bytes = words(&shapes)[0] * 4;
        for max_bytes in [50_400, 50_403, 65_536, 100_000, total_bytes - 4, total_bytes, 1 << 30] {
            let groups = partition(&shapes, max_bytes).unwrap();
            let mut next = 0;
            for g in &groups {
                assert_eq!(g.start, next, "{max_bytes}: {groups:?}");
                assert!(g.end > g.start, "{max_bytes}: {groups:?}");
                let w = words(&shapes[g.clone()]);
                assert!(w.iter().all(|&v| v * 4 <= max_bytes), "{max_bytes}: {g:?} {w:?}");
                next = g.end;
            }
            assert_eq!(next, shapes.len(), "{max_bytes}: {groups:?}");
            assert_eq!(groups.len() == 1, words(&shapes).iter().all(|&v| v * 4 <= max_bytes));
        }
        assert!(partition(&shapes, 50_400).unwrap().len() >= 4);
        assert_eq!(partition(&shapes, 50_396), None);
        assert_eq!(partition(&[(1, 1), (160, 1152)], 160 * 1152 * 4 - 4), None);
        assert_eq!(partition(&[(1, 1), (160, 1152)], 160 * 1152 * 4), Some(vec![0..1, 1..2]));
        assert_eq!(partition(&[], 16), Some(vec![]));
    }
}
