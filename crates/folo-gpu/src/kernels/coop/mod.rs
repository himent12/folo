//! Tensor-core (cooperative-matrix) f16 GEMM and implicit-GEMM conv: f16 inputs, f32 accumulation, f16 or f32
//! output, fused `alpha`, bias and activation (`EXPERIMENTAL_COOPERATIVE_MATRIX`, 16×16×16 f16→f32, 32-wide
//! subgroups).

mod convolution;
mod matmul;
mod shader;
mod support;

use crate::context::GpuContext;
use crate::error::{Result, shape_err};

pub use self::convolution::conv2d;
pub(crate) use self::convolution::{
    encode_conv_backward_input_phase, encode_conv_backward_input_subpixel, encode_conv_backward_weight,
    encode_conv_split, stride2_dx_tile,
};
pub use self::matmul::gemm;
pub(crate) use self::matmul::{encode_gemm, encode_gemm_cat, encode_gemm_res};
pub use self::support::adapter_unavailable_reason;
pub(crate) use self::support::{
    FEATURES, adapter_supports, experimental_opt_in, self_test, unavailable_reason,
};

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&crate::pipeline::KernelDef] =
    &[&shader::COOP, &shader::COOP_CAT, &shader::COOP_RES, &shader::COOP_SITES, &support::PROBE];

const PAD: u32 = 8;
const FRAG: u32 = 256;

/// Tile configuration of the tensor-core kernels (`bm × bn` tile, `wgm · wgn` subgroups of 32, `bk` depth).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoopConfig {
    /// Tile rows.
    pub bm: u32,
    /// Tile columns.
    pub bn: u32,
    /// Tile depth (multiple of 16).
    pub bk: u32,
    /// Subgroup rows.
    pub wgm: u32,
    /// Subgroup columns (`wgm · wgn ∈ {2, 4, 8}`).
    pub wgn: u32,
}

impl CoopConfig {
    /// 128×128 tiles, 4×2 fragments/subgroup (256 threads).
    pub const C128X128: Self = Self { bm: 128, bn: 128, bk: 32, wgm: 2, wgn: 4 };
    /// 64×128 tiles, 2×2 fragments/subgroup (256 threads).
    pub const C64X128: Self = Self { bm: 64, bn: 128, bk: 32, wgm: 2, wgn: 4 };
    /// 64×64 tiles, 2×2 fragments/subgroup (128 threads).
    pub const C64X64: Self = Self { bm: 64, bn: 64, bk: 32, wgm: 2, wgn: 2 };
    /// 32×128 tiles, 2×2 fragments/subgroup (128 threads).
    pub const C32X128: Self = Self { bm: 32, bn: 128, bk: 32, wgm: 1, wgn: 4 };
    /// 32×128 tiles, depth 16, 2×2 fragments/subgroup (128 threads; for `K <= 16`).
    pub const C32X128_K16: Self = Self { bm: 32, bn: 128, bk: 16, wgm: 1, wgn: 4 };
    /// 32×64 tiles, 1×2 fragments/subgroup (128 threads).
    pub const C32X64: Self = Self { bm: 32, bn: 64, bk: 32, wgm: 2, wgn: 2 };
    /// 32×64 tiles, depth 16, 1×2 fragments/subgroup (128 threads; for `K <= 16`).
    pub const C32X64_K16: Self = Self { bm: 32, bn: 64, bk: 16, wgm: 2, wgn: 2 };
    /// 32×32 tiles, 1×1 fragment/subgroup (128 threads).
    pub const C32X32: Self = Self { bm: 32, bn: 32, bk: 32, wgm: 2, wgn: 2 };
    /// 16×256 tiles, 1×2 fragments/subgroup (256 threads).
    pub const C16X256: Self = Self { bm: 16, bn: 256, bk: 32, wgm: 1, wgn: 8 };
    /// 16×256 tiles, depth 16, 1×2 fragments/subgroup (256 threads; for `K <= 16`).
    pub const C16X256_K16: Self = Self { bm: 16, bn: 256, bk: 16, wgm: 1, wgn: 8 };
    /// 16×64 tiles, 1×1 fragment/subgroup (128 threads).
    pub const C16X64: Self = Self { bm: 16, bn: 64, bk: 32, wgm: 1, wgn: 4 };
    /// 16×32 tiles, 1×1 fragment/subgroup (64 threads).
    pub const C16X32: Self = Self { bm: 16, bn: 32, bk: 32, wgm: 1, wgn: 2 };

    /// Returns this tile with depth `bk` (must be a multiple of 16 in `16..=64`).
    pub const fn with_bk(self, bk: u32) -> Self {
        Self { bk, ..self }
    }

    /// Subgroups per workgroup (`2`, `4` or `8`).
    pub const fn subgroups(&self) -> u32 {
        self.wgm * self.wgn
    }
    /// Invocations per workgroup (`64`, `128` or `256`).
    pub const fn threads(&self) -> u32 {
        self.subgroups() * 32
    }
    fn fm(&self) -> u32 {
        self.bm / 16 / self.wgm
    }
    fn fnn(&self) -> u32 {
        self.bn / 16 / self.wgn
    }

    /// Whether the generator supports this configuration.
    pub fn valid(&self) -> bool {
        let Self { bm, bn, bk, wgm, wgn } = *self;
        let sgs = wgm.saturating_mul(wgn);
        if [bm, bn, bk, wgm, wgn].contains(&0) || !matches!(sgs, 2 | 4 | 8) || bk > 64 {
            return false;
        }
        let threads = sgs * 32;
        bn <= threads
            && bm.is_multiple_of(16 * wgm)
            && bn.is_multiple_of(16 * wgn)
            && bk.is_multiple_of(16)
            && [bk, bk / 4, bm, bm / 4, bn, bn / 4].iter().all(|&i| i > 0 && threads.is_multiple_of(i))
            && (bk * bn).is_multiple_of(threads)
    }

    /// Workgroup memory bytes for double-buffered row-major tiles plus epilogue scratch.
    pub fn workgroup_bytes(&self) -> u32 {
        self.workgroup_bytes_for(false, false, true)
    }

    pub(crate) fn workgroup_bytes_for(&self, a_col: bool, b_col: bool, double_buf: bool) -> u32 {
        let a = if a_col { self.bk * (self.bm + PAD) } else { self.bm * (self.bk + PAD) };
        let b = if b_col { self.bn * (self.bk + PAD) } else { self.bk * (self.bn + PAD) };
        let bufs = if double_buf { 2 } else { 1 };
        bufs * (a + b) * 2 + self.subgroups() * FRAG * 4
    }
}

pub(crate) fn col_major_tiles(
    ctx: &GpuContext,
    cfg: CoopConfig,
    want_a: bool,
    want_b: bool,
    double_buf: bool,
) -> (bool, bool) {
    let max = ctx.caps().max_workgroup_storage;
    let a_col = want_a && cfg.workgroup_bytes_for(true, false, double_buf) <= max;
    let b_col = want_b && cfg.workgroup_bytes_for(a_col, true, double_buf) <= max;
    (a_col, b_col)
}

pub(crate) fn tune_bk(cfg: CoopConfig, k: usize) -> CoopConfig {
    if k > 0 && k <= 16 { cfg.with_bk(16) } else { cfg }
}

/// Picks a tile configuration for an `m × n` output (times `batch`).
pub fn pick_config(m: usize, n: usize, batch: usize) -> CoopConfig {
    const MAX_WG: usize = 65_535;
    if m <= 16 {
        if (n <= 32 || n.div_ceil(32).saturating_mul(batch) <= 128) && n.div_ceil(32) <= MAX_WG {
            return CoopConfig::C16X32;
        }
        if (n <= 64 || n.div_ceil(64).saturating_mul(batch) <= 128) && n.div_ceil(64) <= MAX_WG {
            return CoopConfig::C16X64;
        }
        return CoopConfig::C16X256;
    }
    if m <= 32 {
        if (n <= 32 || n.div_ceil(32).saturating_mul(batch) <= 128) && n.div_ceil(32) <= MAX_WG {
            return CoopConfig::C32X32;
        }
        if (n <= 64 || n.div_ceil(64).saturating_mul(batch) <= 128) && n.div_ceil(64) <= MAX_WG {
            return CoopConfig::C32X64;
        }
        return CoopConfig::C32X128;
    }
    for cfg in [CoopConfig::C128X128, CoopConfig::C64X128] {
        let (bm, bn) = (cfg.bm as usize, cfg.bn as usize);
        let groups = m.div_ceil(bm).saturating_mul(n.div_ceil(bn)).saturating_mul(batch);
        if groups >= 128 && (m.div_ceil(bm).saturating_mul(bm) as f64 / m as f64) <= 1.25 {
            return cfg;
        }
    }
    let groups_64 = m.div_ceil(64).saturating_mul(n.div_ceil(64)).saturating_mul(batch);
    if groups_64 < 80 {
        if n <= 64 && m.div_ceil(16) <= MAX_WG && n.div_ceil(32) <= MAX_WG {
            return CoopConfig::C16X32;
        }
        if m.div_ceil(32) <= MAX_WG && n.div_ceil(32) <= MAX_WG {
            return CoopConfig::C32X32;
        }
    }
    CoopConfig::C64X64
}

/// [`pick_config`] for convs: avoids `C128X128` occupancy cliffs on Ada and picks compact tiles on small
/// spatial planes (`C16X32`/`C16X64` for `m <= 16` up to `n <= 32`/`128`, `C32X32`/`C32X64` for `n <= 32`/`64`
/// when `m > 16` and `m.div_ceil(32) <= 65_535`, else `C32X128`/`C64X64`/`C64X128`).
pub fn pick_config_conv(m: usize, n: usize) -> CoopConfig {
    match (m, n) {
        (0..=16, 0..=32) => CoopConfig::C16X32,
        (0..=16, 33..=128) => CoopConfig::C16X64,
        (0..=16, _) => CoopConfig::C16X256,
        (17..=32, 0..=32) => CoopConfig::C32X32,
        (17..=32, 33..=64) => CoopConfig::C32X64,
        (17..=32, _) => CoopConfig::C32X128,
        (_, 0..=32) if m.div_ceil(32) <= 65_535 => CoopConfig::C32X32,
        (_, 33..=64) if m.div_ceil(32) <= 65_535 => CoopConfig::C32X64,
        _ if (m >= 128 && n >= 6400) || n.div_ceil(64) > 65_535 => CoopConfig::C64X128,
        _ => CoopConfig::C64X64,
    }
}

/// Batch-aware conv tile picker: picks `C32X32` for `batch == 1`, `n <= 400`, and `17 <= m <= 512`,
/// `C32X64` for `batch == 1`, `401 <= n <= 1600`, and `33 <= m <= 256`, delegating all other shapes
/// (including batched small-`n` planes) to [`pick_config_conv`].
pub fn pick_config_conv_batched(m: usize, n: usize, batch: usize) -> CoopConfig {
    if batch == 1 && n <= 400 && (17..=512).contains(&m) {
        CoopConfig::C32X32
    } else if batch == 1 && (401..=1600).contains(&n) && (33..=256).contains(&m) {
        CoopConfig::C32X64
    } else {
        pick_config_conv(m, n)
    }
}

pub(crate) fn conv_config_batched(
    ctx: &GpuContext,
    m: usize,
    n: usize,
    k: usize,
    batch: usize,
) -> Option<CoopConfig> {
    let c = tune_bk(pick_config_conv_batched(m, n, batch), k);
    fits_for(ctx, c, k > c.bk as usize).then_some(c)
}

fn fits_for(ctx: &GpuContext, cfg: CoopConfig, double_buf: bool) -> bool {
    cfg.valid() && cfg.workgroup_bytes_for(false, false, double_buf) <= ctx.caps().max_workgroup_storage
}

fn resolve_for(
    ctx: &GpuContext,
    cfg: Option<CoopConfig>,
    k: usize,
    pick: impl FnOnce() -> CoopConfig,
) -> Result<Option<CoopConfig>> {
    match cfg {
        Some(c) if fits_for(ctx, c, k > c.bk as usize) => Ok(Some(c)),
        Some(c) => Err(shape_err(format!("invalid tensor-core tile config {c:?} for this device"))),
        None => {
            let c = pick();
            Ok(fits_for(ctx, c, k > c.bk as usize).then_some(c))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_config_keeps_batched_narrow_n_compact() {
        assert_eq!(pick_config(16, 16, 512), CoopConfig::C16X32);
        assert_eq!(pick_config(16, 48, 512), CoopConfig::C16X64);
        assert_eq!(pick_config(24, 32, 256), CoopConfig::C32X32);
        assert_eq!(pick_config(24, 48, 256), CoopConfig::C32X64);
    }
}
