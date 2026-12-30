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
const MAX_WG: usize = 65_535;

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
    /// 64×128 tiles, 2×4 fragments/subgroup (128 threads).
    pub const C64X128_S4: Self = Self { bm: 64, bn: 128, bk: 32, wgm: 2, wgn: 2 };
    /// 128×64 tiles, 4×2 fragments/subgroup (128 threads).
    pub const C128X64_S4: Self = Self { bm: 128, bn: 64, bk: 32, wgm: 2, wgn: 2 };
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
    /// [`Self::threads`] scaled to the tile area, for planning how many groups fill the GPU.
    fn weight(&self) -> u32 {
        self.threads().max(self.bm * self.bn / 32).min(256)
    }
    /// Workgroups covering `batch` outputs of `m × n`.
    fn groups(&self, m: usize, n: usize, batch: usize) -> usize {
        m.div_ceil(self.bm as usize).saturating_mul(n.div_ceil(self.bn as usize)).saturating_mul(batch)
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

/// Workgroups from which every core holds several, so larger single-buffered tiles pay off.
const CROWDED: usize = 512;

/// Whether tiles are staged in two buffers, loading one while multiplying the other. From 64×64 up, `groups`
/// that crowd the GPU use one: a second resident workgroup hides the staging stall better than the prefetch.
pub(crate) fn double_buffered(cfg: CoopConfig, k: usize, groups: usize) -> bool {
    let area = cfg.bm * cfg.bn;
    let single = cfg.threads() <= 128 && (area > 64 * 64 || (area == 64 * 64 && groups >= CROWDED));
    k > cfg.bk as usize && !single
}

pub(crate) fn tune_bk(cfg: CoopConfig, k: usize) -> CoopConfig {
    if k > 0 && k <= 16 { cfg.with_bk(16) } else { cfg }
}

/// Whether tiles 128 long pad a `len`-long axis at most a tenth more than tiles 64 long.
fn fits_128(len: usize) -> bool {
    let tiles = len.div_ceil(64);
    tiles.next_multiple_of(2) * 10 <= tiles * 11
}

/// Tile of a windowed conv pass with an `m × n` output per image and depth `k` (`tall` as in [`conv_tile`]).
pub(crate) fn windowed_config((m, n, k): (usize, usize, usize), batch: usize, tall: bool) -> CoopConfig {
    // Long-K non-pointwise convs (e.g. K = 2304 at P4/P5) already split K into 4-8 workgroup
    // slices, so halving BM from 64 to 32 only doubles input-B traffic without adding occupancy.
    let base = if k > 1152 && ((m > 256 && n <= 400) || (m >= 128 && (401..=1600).contains(&n))) {
        pick_config_conv(m, n)
    } else {
        pick_config_conv_batched(m, n, batch)
    };
    let large = matches!(base, CoopConfig::C64X64 | CoopConfig::C64X128);
    // Input gradients read the weight one scalar at a time, so sharing it across a wide tile beats less padding.
    tune_bk(if large && !tall { CoopConfig::C64X128_S4 } else { conv_tile(base, (m, n), tall, true) }, k)
}

fn crowded(m: usize, n: usize, batch: usize) -> bool {
    CoopConfig::C64X128_S4.groups(m, n, batch) >= CROWDED
}

/// Swaps a conv's 64-row tile for the 128-thread one that suits its pass: `B` loads dominate the forward and
/// weight-gradient passes and tall tiles share them (`tall`), other passes prefer wide tiles, and too few groups
/// (`!large`) or an axis that would pad keep 64×64.
fn conv_tile(cfg: CoopConfig, (m, n): (usize, usize), tall: bool, large: bool) -> CoopConfig {
    if !matches!(cfg, CoopConfig::C64X64 | CoopConfig::C64X128) || n.div_ceil(128) > MAX_WG {
        cfg
    } else if n.div_ceil(64) > MAX_WG || (large && !tall && fits_128(n)) {
        CoopConfig::C64X128_S4
    } else if large && tall && fits_128(m) {
        CoopConfig::C128X64_S4
    } else {
        CoopConfig::C64X64
    }
}

/// Picks a tile configuration for an `m × n` output (times `batch`).
pub fn pick_config(m: usize, n: usize, batch: usize) -> CoopConfig {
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
    if m.div_ceil(64) > MAX_WG {
        return CoopConfig::C128X128;
    }
    if n.div_ceil(64) > MAX_WG || (crowded(m, n, batch) && fits_128(n)) {
        return CoopConfig::C64X128_S4;
    }
    let groups_64 = CoopConfig::C64X64.groups(m, n, batch);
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
    let c = tune_bk(conv_tile(pick_config_conv_batched(m, n, batch), (m, n), false, crowded(m, n, batch)), k);
    fits_for(ctx, c, k).then_some(c)
}

fn fits_for(ctx: &GpuContext, cfg: CoopConfig, k: usize) -> bool {
    let bytes = cfg.workgroup_bytes_for(false, false, double_buffered(cfg, k, 0));
    cfg.valid() && bytes <= ctx.caps().max_workgroup_storage
}

fn resolve_for(
    ctx: &GpuContext,
    cfg: Option<CoopConfig>,
    k: usize,
    pick: impl FnOnce() -> CoopConfig,
) -> Result<Option<CoopConfig>> {
    match cfg {
        Some(c) if fits_for(ctx, c, k) => Ok(Some(c)),
        Some(c) => Err(shape_err(format!("invalid tensor-core tile config {c:?} for this device"))),
        None => {
            let c = pick();
            Ok(fits_for(ctx, c, k).then_some(c))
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

    #[test]
    fn crowded_outputs_take_128_thread_tiles_that_do_not_pad() {
        use CoopConfig as C;
        // ViT-S forward at batch 24, 8 and 1, then a width that would pad 128-column tiles by a third.
        assert_eq!(pick_config(38_496, 384, 1), C::C64X128_S4);
        assert_eq!(pick_config(12_832, 384, 1), C::C64X128_S4);
        assert_eq!(pick_config(1_604, 384, 1), C::C64X64);
        assert_eq!(pick_config(38_496, 192, 1), C::C64X64);
        assert!([128, 256, 700, 6400].into_iter().all(fits_128));
        assert!([1, 64, 192, 320, 400].into_iter().all(|n| !fits_128(n)));
        // Windowed forward and weight gradients share `B` across tall tiles, input gradients take wide ones.
        assert_eq!(windowed_config((256, 6400, 2304), 24, true), C::C128X64_S4);
        assert_eq!(windowed_config((256, 6400, 2304), 24, false), C::C64X128_S4);
        assert_eq!(windowed_config((192, 1600, 1728), 24, true), C::C64X64);
        assert_eq!(windowed_config((192, 400, 1728), 24, false), C::C64X128_S4);
        assert_eq!(windowed_config((192, 400, 1728), 1, true), C::C32X32);
        // Axes past the dispatch limit keep a tile that fits it.
        for (m, n) in [(4_194_241, 64), (64, 4_194_241), (40, 4_194_241), (4_194_240, 4_194_240)] {
            let c = pick_config(m, n, 1);
            assert!(m.div_ceil(c.bm as usize) <= MAX_WG && n.div_ceil(c.bn as usize) <= MAX_WG, "{c:?}");
        }
    }

    #[test]
    fn single_buffering_follows_tile_size_and_occupancy() {
        for c in [CoopConfig::C64X128_S4, CoopConfig::C128X64_S4] {
            assert!(c.valid() && c.with_bk(16).valid() && !double_buffered(c, 4096, 1));
            assert!(2 * c.workgroup_bytes_for(false, false, false) <= 48 << 10);
        }
        assert!(double_buffered(CoopConfig::C64X64, 4096, CROWDED - 1));
        assert!(!double_buffered(CoopConfig::C64X64, 4096, CROWDED));
        assert!(double_buffered(CoopConfig::C32X32, 4096, usize::MAX));
        assert!(double_buffered(CoopConfig::C64X128, 4096, usize::MAX));
        assert!(!double_buffered(CoopConfig::C32X32, 32, 1));
    }
}
