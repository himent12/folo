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
    encode_conv, encode_conv_backward_input, encode_conv_backward_input_phase,
    encode_conv_backward_input_subpixel, encode_conv_backward_weight, encode_conv_cat, encode_conv_res,
    encode_conv_sites, encode_conv_up2x, stride2_dx_tile,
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
    /// 32×64 tiles, 1×2 fragments/subgroup (128 threads).
    pub const C32X64: Self = Self { bm: 32, bn: 64, bk: 32, wgm: 2, wgn: 2 };
    /// 32×32 tiles, 1×1 fragment/subgroup (128 threads).
    pub const C32X32: Self = Self { bm: 32, bn: 32, bk: 32, wgm: 2, wgn: 2 };
    /// 16×256 tiles, 1×2 fragments/subgroup (256 threads).
    pub const C16X256: Self = Self { bm: 16, bn: 256, bk: 32, wgm: 1, wgn: 8 };
    /// 16×64 tiles, 1×1 fragment/subgroup (128 threads).
    pub const C16X64: Self = Self { bm: 16, bn: 64, bk: 32, wgm: 1, wgn: 4 };
    /// 16×32 tiles, 1×1 fragment/subgroup (64 threads).
    pub const C16X32: Self = Self { bm: 16, bn: 32, bk: 32, wgm: 1, wgn: 2 };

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

    /// Workgroup memory bytes for row-major tiles plus epilogue scratch.
    pub fn workgroup_bytes(&self) -> u32 {
        self.workgroup_bytes_for(false, false)
    }

    pub(crate) fn workgroup_bytes_for(&self, a_col: bool, b_col: bool) -> u32 {
        let a = if a_col { self.bk * (self.bm + PAD) } else { self.bm * (self.bk + PAD) };
        let b = if b_col { self.bn * (self.bk + PAD) } else { self.bk * (self.bn + PAD) };
        2 * (a + b) * 2 + self.subgroups() * FRAG * 4
    }
}

pub(crate) fn col_major_tiles(ctx: &GpuContext, cfg: CoopConfig, want_a: bool, want_b: bool) -> (bool, bool) {
    let max = ctx.caps().max_workgroup_storage;
    let a_col = want_a && cfg.workgroup_bytes_for(true, false) <= max;
    let b_col = want_b && cfg.workgroup_bytes_for(a_col, true) <= max;
    (a_col, b_col)
}

/// Picks a tile configuration for an `m × n` output (times `batch`).
pub fn pick_config(m: usize, n: usize, batch: usize) -> CoopConfig {
    if m <= 16 {
        return CoopConfig::C16X256;
    }
    if m <= 32 {
        return CoopConfig::C32X128;
    }
    for cfg in [CoopConfig::C128X128, CoopConfig::C64X128] {
        let (bm, bn) = (cfg.bm as usize, cfg.bn as usize);
        let groups = m.div_ceil(bm).saturating_mul(n.div_ceil(bn)).saturating_mul(batch);
        if groups >= 128 && (m.div_ceil(bm).saturating_mul(bm) as f64 / m as f64) <= 1.25 {
            return cfg;
        }
    }
    CoopConfig::C64X64
}

/// [`pick_config`] for convs: avoids `C128X128` occupancy cliffs on Ada and picks compact tiles on small
/// spatial planes (`C16X32`/`C16X64` for `m <= 16` up to `n <= 32`/`128`, `C32X32`/`C32X64` for `n <= 32`/`64`
/// when `m > 16` and `m.div_ceil(32) <= 65_535`, else `C32X128`/`C64X64`/`C64X128`).
pub fn pick_config_conv(m: usize, n: usize) -> CoopConfig {
    if m <= 16 {
        return if n <= 32 {
            CoopConfig::C16X32
        } else if n <= 128 {
            CoopConfig::C16X64
        } else {
            CoopConfig::C16X256
        };
    }
    if m <= 32 {
        return if n <= 32 {
            CoopConfig::C32X32
        } else if n <= 64 {
            CoopConfig::C32X64
        } else {
            CoopConfig::C32X128
        };
    }
    if n <= 32 && m.div_ceil(32) <= 65_535 {
        return CoopConfig::C32X32;
    }
    if n <= 64 && m.div_ceil(32) <= 65_535 {
        return CoopConfig::C32X64;
    }
    if (m >= 128 && n >= 6400) || n.div_ceil(64) > 65_535 { CoopConfig::C64X128 } else { CoopConfig::C64X64 }
}

/// Batch-aware conv tile picker: picks `C32X32` for `batch == 1`, `n <= 400`, and `17 <= m <= 256`,
/// delegating all other shapes (including batched small-`n` planes) to [`pick_config_conv`].
pub fn pick_config_conv_batched(m: usize, n: usize, batch: usize) -> CoopConfig {
    if batch == 1 && n <= 400 && (17..=256).contains(&m) {
        CoopConfig::C32X32
    } else {
        pick_config_conv(m, n)
    }
}

pub(crate) fn conv_config_batched(ctx: &GpuContext, m: usize, n: usize, batch: usize) -> Option<CoopConfig> {
    Some(pick_config_conv_batched(m, n, batch)).filter(|&c| fits(ctx, c))
}

fn fits(ctx: &GpuContext, cfg: CoopConfig) -> bool {
    cfg.valid() && cfg.workgroup_bytes() <= ctx.caps().max_workgroup_storage
}

fn resolve(
    ctx: &GpuContext,
    cfg: Option<CoopConfig>,
    pick: impl FnOnce() -> CoopConfig,
) -> Result<Option<CoopConfig>> {
    match cfg {
        Some(c) if fits(ctx, c) => Ok(Some(c)),
        Some(c) => Err(shape_err(format!("invalid tensor-core tile config {c:?} for this device"))),
        None => Ok(Some(pick()).filter(|&c| fits(ctx, c))),
    }
}
