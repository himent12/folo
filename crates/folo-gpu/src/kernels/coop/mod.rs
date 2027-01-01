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
    encode_conv_split, experimental_short_conv_eligible, stride2_dx_tile,
};
pub use self::matmul::gemm;
pub(crate) use self::matmul::{encode_gemm, encode_gemm_cat, encode_gemm_res};
pub use self::support::adapter_unavailable_reason;
pub(crate) use self::support::{
    FEATURES, adapter_supports, experimental_opt_in, self_test, tested_on, unavailable_reason,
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
    /// [`Self::threads`] scaled to the tile's size, for planning how many groups fill the GPU.
    fn weight(&self) -> u32 {
        self.threads().max(self.bm * self.bn / 32 * self.bk.max(32) / 32).min(256)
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
/// So do 64-deep tiles, which stall half as often.
pub(crate) fn double_buffered(cfg: CoopConfig, k: usize, groups: usize) -> bool {
    let area = cfg.bm * cfg.bn;
    let single = cfg.threads() <= 128
        && (area > 64 * 64
            || (area == 64 * 64 && groups >= CROWDED)
            || (cfg.threads() == 128 && cfg.bk > 32));
    k > cfg.bk as usize && !single
}

pub(crate) fn tune_bk(cfg: CoopConfig, k: usize) -> CoopConfig {
    if k > 0 && k <= 16 { cfg.with_bk(16) } else { cfg }
}

/// [`double_buffered`] for a windowed conv launch of `groups` workgroups. Its 64×64 tiles use one buffer at any
/// occupancy, except in the range where unsplit groups need a second, mostly empty round of the GPU's cores
/// (measured on an RTX 4080 SUPER: one buffer is up to 20% slower there and up to 38% faster elsewhere).
fn conv_double_buffered(cfg: CoopConfig, k: usize, conv_mode: u32, groups: usize, splits: usize) -> bool {
    let from = if conv_mode == 2 { 401 } else { 481 };
    let second_round = splits == 1 && (from..=640).contains(&groups);
    double_buffered(cfg, k, if second_round { 0 } else { usize::MAX })
}

/// Whether tiles 128 long pad a `len`-long axis at most `percent` more than tiles 64 long.
fn fits_128(len: usize, percent: usize) -> bool {
    let tiles = len.div_ceil(64);
    tiles.next_multiple_of(2) * 100 <= tiles * (100 + percent)
}

/// Workgroups from which windowed forward convs and stride-1 input gradients gain from 128-long tiles.
const BUSY: usize = 240;

/// Default tile of a windowed conv pass with an `m × n` output per image and depth `k` (`tall` as in
/// [`conv_tile`]).
pub(crate) fn windowed_config((m, n, k): (usize, usize, usize), batch: usize, tall: bool) -> CoopConfig {
    windowed_config_for((m, n, k), batch, tall, false)
}

/// [`windowed_config`], optionally enabling experimental shorter tiles for a batch-1 ungrouped forward conv
/// when the split-K count and chunk boundaries are unchanged.
pub(crate) fn windowed_config_for(
    (m, n, k): (usize, usize, usize),
    batch: usize,
    tall: bool,
    experimental_short: bool,
) -> CoopConfig {
    // Long-K non-pointwise convs (e.g. K = 2304 at P4/P5) already split K into 4-8 workgroup
    // slices, so halving BM from 64 to 32 only doubles input-B traffic without adding occupancy.
    let base = if k > 1152 && ((m > 256 && n <= 400) || (m >= 128 && (401..=1600).contains(&n))) {
        pick_config_conv(m, n)
    } else {
        pick_config_conv_batched(m, n, batch)
    };
    // Input gradients read the weight one scalar at a time; sharing it across a wide tile is worth more padding.
    let (tile, padding) = if tall { (CoopConfig::C128X64_S4, 10) } else { (CoopConfig::C64X128_S4, 15) };
    let busy = tile.groups(m, n, batch) >= BUSY;
    let default = tune_bk(conv_tile(base, (m, n), tall, busy.then_some(padding)), k);
    if !experimental_short || !tall || batch != 1 || !(1..=32).contains(&m) || n <= 400 {
        return default;
    }
    let short = tune_bk(pick_config_forward_experimental(m, n, 1), k);
    if short == default {
        return default;
    }
    // Preserve both the split-K count and chunk boundary so floating-point reduction order stays identical.
    let split = |c: CoopConfig| {
        crate::kernels::conv::split::plan(c.bk as usize, k, c.groups(m, n, 1), 1, m.saturating_mul(n), None)
    };
    if split(short) == split(default) { short } else { default }
}

fn crowded(m: usize, n: usize, batch: usize) -> bool {
    CoopConfig::C64X128_S4.groups(m, n, batch) >= CROWDED
}

/// Swaps a conv's 64-row tile for the 128-thread one that suits its pass: `B` loads dominate the forward and
/// weight-gradient passes and tall tiles share them (`tall`), other passes prefer wide tiles. An axis that would
/// pad more than `padding` percent keeps 64×64, and so does `None` (too few groups).
fn conv_tile(cfg: CoopConfig, (m, n): (usize, usize), tall: bool, padding: Option<usize>) -> CoopConfig {
    let fits = |len| padding.is_some_and(|p| fits_128(len, p));
    if !matches!(cfg, CoopConfig::C64X64 | CoopConfig::C64X128) || n.div_ceil(128) > MAX_WG {
        cfg
    } else if n.div_ceil(64) > MAX_WG || (!tall && fits(n)) {
        CoopConfig::C64X128_S4
    } else if tall && fits(m) {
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
    if n.div_ceil(64) > MAX_WG || (crowded(m, n, batch) && fits_128(n, 10)) {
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

/// Base tile of a conv from its output shape alone: compact tiles on small planes (`C16X32`/`C16X64` for
/// `m <= 16` up to `n <= 32`/`128`, `C32X32`/`C32X64` for `n <= 32`/`64` when `m > 16` and
/// `m.div_ceil(32) <= 65_535`), `C32X128` for `m <= 32`, else `C64X64`/`C64X128`. The automatic conv routes then
/// swap those last two for a 128-thread tile by pass and occupancy ([`conv_tile`]). Only `C128X128` covers over
/// 4,194,240 rows.
pub fn pick_config_conv(m: usize, n: usize) -> CoopConfig {
    match (m, n) {
        _ if m.div_ceil(64) > MAX_WG => CoopConfig::C128X128,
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

/// Workgroups below which a large GPU may have idle cores, eligible for experimental shorter tiles.
const IDLE: usize = 64;

/// Experimental shorter tile for a single-image, ungrouped forward conv (`batch == 1`, `1..=32` channels,
/// `n > 400`).
///
/// Outputs of up to 32 channels normally use wide tiles (`C32X128` or `C16X256`). When `batch == 1` and those
/// wide tiles give fewer than [`IDLE`] workgroups, this delegates to [`pick_config`], which selects 32- or
/// 64-column tiles only while they stay within 128 workgroups (so wider shapes such as `m <= 16, n > 8192` keep
/// `C16X256`). Grouped convs, `batch != 1`, and all other shapes stay on [`pick_config_conv_batched`].
pub fn pick_config_forward_experimental(m: usize, n: usize, batch: usize) -> CoopConfig {
    let wide = pick_config_conv_batched(m, n, batch);
    if batch == 1 && (1..=32).contains(&m) && n > 400 && wide.groups(m, n, 1) < IDLE {
        pick_config(m, n, 1)
    } else {
        wide
    }
}

/// Tile of a 1×1 conv pass that fits this device. When `experimental_short` is `true`, eligible batch-1 narrow
/// outputs may take shorter tiles via [`pick_config_forward_experimental`].
pub(crate) fn conv_config_batched(
    ctx: &GpuContext,
    m: usize,
    n: usize,
    k: usize,
    batch: usize,
    experimental_short: bool,
) -> Option<CoopConfig> {
    let padding = crowded(m, n, batch).then_some(10);
    let pick = if experimental_short { pick_config_forward_experimental } else { pick_config_conv_batched };
    let c = tune_bk(conv_tile(pick(m, n, batch), (m, n), false, padding), k);
    let plan = |c: CoopConfig| Ok((double_buffered(c, k, c.groups(m, n, batch)), ()));
    fit(c, ctx.caps().max_workgroup_storage, plan).ok().flatten().map(|_| c)
}

/// Plans `cfg`'s launch with `plan` (its buffering and anything else the caller needs) and checks that a valid
/// tile staged that way fits `max` bytes of workgroup memory.
fn fit<T>(
    cfg: CoopConfig,
    max: u32,
    plan: impl FnOnce(CoopConfig) -> Result<(bool, T)>,
) -> Result<Option<(CoopConfig, bool, T)>> {
    let fits = |double_buf| cfg.workgroup_bytes_for(false, false, double_buf) <= max;
    if !cfg.valid() || !fits(false) {
        return Ok(None);
    }
    let (double_buf, t) = plan(cfg)?;
    Ok(fits(double_buf).then_some((cfg, double_buf, t)))
}

/// The tile (`cfg`, which must fit, or `pick`), whether it is double-buffered, and its [`fit`] plan.
/// `None` when the automatic pick does not fit this device.
fn resolve_for<T>(
    ctx: &GpuContext,
    cfg: Option<CoopConfig>,
    pick: impl FnOnce() -> CoopConfig,
    plan: impl FnOnce(CoopConfig) -> Result<(bool, T)>,
) -> Result<Option<(CoopConfig, bool, T)>> {
    let max = ctx.caps().max_workgroup_storage;
    match cfg {
        Some(c) => fit(c, max, plan)?
            .map(Some)
            .ok_or_else(|| shape_err(format!("invalid tensor-core tile config {c:?} for this device"))),
        None => fit(pick(), max, plan),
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
    fn experimental_short_forward_tiles_respect_opt_in_batch_and_split_boundaries() {
        use CoopConfig as C;
        // (output channels, pixels, batch), experimental tile and its workgroups.
        for ((m, n, batch), want, groups) in [
            // Eligible batch-1 narrow shapes that shorten.
            ((32, 1600, 1), C::C32X32, 50),
            ((32, 4096, 1), C::C32X32, 128),
            ((32, 6400, 1), C::C32X64, 100),
            ((32, 8064, 1), C::C32X64, 126),
            ((16, 1600, 1), C::C16X32, 50),
            ((16, 4096, 1), C::C16X32, 128),
            ((16, 6400, 1), C::C16X64, 100),
            ((16, 8192, 1), C::C16X64, 128),
            // Batch-1 shapes that stay wide: >= 64 wide groups, or shorter tiles exceeding 128 groups.
            ((32, 8065, 1), C::C32X128, 64),
            ((32, 8192, 1), C::C32X128, 64),
            ((16, 8193, 1), C::C16X256, 33),
            ((16, 10_000, 1), C::C16X256, 40),
            ((16, 25_600, 1), C::C16X256, 100),
            ((32, 25_600, 1), C::C32X128, 200),
            // Multi-image and grouped calls (batch > 1) stay wide, including 16x6400 B2 (where pick_config also
            // keeps C16X256 because 64-column tiles would exceed 128 workgroups).
            ((32, 1600, 2), C::C32X128, 26),
            ((32, 1600, 4), C::C32X128, 52),
            ((16, 6400, 2), C::C16X256, 50),
            ((32, 1600, 16), C::C32X128, 208),
            ((32, 400, 16), C::C32X128, 64),
            ((16, 6400, 16), C::C16X256, 400),
        ] {
            let c = pick_config_forward_experimental(m, n, batch);
            assert_eq!((c, c.groups(m, n, batch)), (want, groups), "{m} x {n} x{batch}");
        }
        assert_eq!(pick_config(16, 6400, 2), C::C16X256);
        // Zero/small planes and more than 32 channels keep their default tiles.
        for (m, n, batch) in [
            (0, 1600, 1),
            (16, 64, 8),
            (16, 400, 1),
            (32, 100, 16),
            (32, 400, 1),
            (32, 400, 2),
            (33, 1600, 1),
            (64, 6400, 1),
        ] {
            let before = pick_config_conv_batched(m, n, batch);
            assert_eq!(pick_config_forward_experimental(m, n, batch), before, "{m} x {n} x{batch}");
        }
        // Default windowed_config is unchanged; opt-in shortens only when split-K boundaries match.
        assert_eq!(windowed_config((32, 1600, 288), 1, true), C::C32X128);
        assert_eq!(windowed_config((32, 6400, 144), 1, true), C::C32X128);
        assert_eq!(windowed_config((16, 6400, 288), 1, true), C::C16X256);
        assert_eq!(windowed_config((32, 6400, 2304), 1, true), C::C32X128);

        assert_eq!(windowed_config_for((32, 1600, 288), 1, true, true), C::C32X32);
        assert_eq!(windowed_config_for((32, 1600, 576), 1, true, true), C::C32X32);
        assert_eq!(windowed_config_for((32, 6400, 144), 1, true, true), C::C32X64);
        assert_eq!(windowed_config_for((32, 6400, 576), 1, true, true), C::C32X64);
        assert_eq!(windowed_config_for((16, 6400, 288), 1, true, true), C::C16X64);
        assert_eq!(windowed_config_for((16, 1600, 16), 1, true, true), C::C16X32.with_bk(16));

        // Input gradients, batch > 1, and long-K > 1152 wide layers never change under opt-in.
        assert_eq!(windowed_config_for((32, 1600, 288), 1, false, true), C::C32X128);
        assert_eq!(windowed_config_for((32, 1600, 288), 2, true, true), C::C32X128);
        assert_eq!(windowed_config_for((32, 1600, 288), 4, true, true), C::C32X128);
        assert_eq!(windowed_config_for((16, 6400, 288), 2, true, true), C::C16X256);
        assert_eq!(windowed_config_for((256, 1600, 2304), 1, true, true), C::C64X64);

        // Shapes whose split-K count or chunk boundary would shift stay on the default wide tile
        // (including B1 M32 N6400 K2304: 8x288 vs 5x480).
        let plan_split = |c: C, m, n, k| {
            crate::kernels::conv::split::plan(c.bk as usize, k, c.groups(m, n, 1), 1, m * n, None)
        };
        assert_eq!(plan_split(C::C32X128, 32, 6400, 2304), (8, 288));
        assert_eq!(plan_split(C::C32X64, 32, 6400, 2304), (5, 480));
        assert_eq!(windowed_config_for((32, 6400, 2304), 1, true, true), C::C32X128);
        assert_eq!(windowed_config_for((32, 6400, 1728), 1, true, true), C::C32X128);
        assert_eq!(windowed_config_for((16, 6400, 1728), 1, true, true), C::C16X256);
        assert_eq!(windowed_config_for((32, 4096, 1440), 1, true, true), C::C32X128);

        for m in [1, 16, 24, 32] {
            for n in [401, 1600, 4096, 6400, 8064, 8192, 8193] {
                for k in [9, 16, 144, 288, 576, 1152, 1440, 1728, 2304, 4608] {
                    let def = windowed_config((m, n, k), 1, true);
                    let exp = windowed_config_for((m, n, k), 1, true, true);
                    assert_eq!(plan_split(def, m, n, k), plan_split(exp, m, n, k), "{m}x{n}x{k}");
                }
            }
        }
    }

    #[test]
    fn crowded_outputs_take_128_thread_tiles_that_do_not_pad() {
        use CoopConfig as C;
        // ViT-S forward at batch 24, 8 and 1, then a width that would pad 128-column tiles by a third.
        assert_eq!(pick_config(38_496, 384, 1), C::C64X128_S4);
        assert_eq!(pick_config(12_832, 384, 1), C::C64X128_S4);
        assert_eq!(pick_config(1_604, 384, 1), C::C64X64);
        assert_eq!(pick_config(38_496, 192, 1), C::C64X64);
        assert!([128, 256, 700, 6400].into_iter().all(|n| fits_128(n, 10)));
        assert!([1, 64, 192, 320, 400].into_iter().all(|n| !fits_128(n, 10)));
        assert!(fits_128(400, 15) && !fits_128(320, 15));
        // Windowed forward and weight gradients share `B` across tall tiles, input gradients take wide ones.
        assert_eq!(windowed_config((256, 6400, 2304), 24, true), C::C128X64_S4);
        assert_eq!(windowed_config((256, 6400, 2304), 24, false), C::C64X128_S4);
        assert_eq!(windowed_config((192, 1600, 1728), 24, true), C::C64X64);
        assert_eq!(windowed_config((192, 400, 1728), 24, false), C::C64X128_S4);
        // Few groups (10, 12 and 20 px planes at a low batch) and planes that pad (12 px) keep 64×64.
        for ((m, n), batch) in [((384, 100), 1), ((384, 100), 8), ((192, 144), 64), ((192, 400), 8)] {
            assert_eq!(windowed_config((m, n, 9 * m), batch, false), C::C64X64, "({m}, {n}) x{batch}");
        }
        assert_eq!(windowed_config((256, 400, 2304), 2, true), C::C64X64);
        assert_eq!(windowed_config((384, 100, 3456), 48, false), C::C64X128_S4);
        assert_eq!(windowed_config((192, 400, 1728), 1, true), C::C32X32);
        // Axes past the dispatch limit keep a tile that fits it.
        for (m, n) in [(4_194_241, 64), (64, 4_194_241), (40, 4_194_241), (4_194_240, 4_194_240)] {
            for c in [
                pick_config(m, n, 1),
                pick_config_conv_batched(m, n, 1),
                pick_config_forward_experimental(m, n, 1),
                windowed_config((m, n, 9), 1, true),
                windowed_config_for((m, n, 9), 1, true, true),
                windowed_config((m, n, 9), 1, false),
            ] {
                assert!(m.div_ceil(c.bm as usize) <= MAX_WG && n.div_ceil(c.bn as usize) <= MAX_WG, "{c:?}");
            }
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
        // Windowed 64×64 launches: two buffers only where an unsplit launch spills into a second round.
        let conv =
            |mode, groups, splits| conv_double_buffered(CoopConfig::C64X64, 1728, mode, groups, splits);
        for (mode, first) in [(1, 481), (2, 401)] {
            assert!(!conv(mode, 100, 1) && !conv(mode, first - 1, 1) && !conv(mode, 641, 1));
            assert!(conv(mode, first, 1) && conv(mode, 640, 1) && !conv(mode, first, 2));
        }
        assert!(!conv_double_buffered(CoopConfig::C64X128_S4, 1728, 2, 500, 1));
    }

    #[test]
    fn fit_checks_validity_first_and_the_buffering_in_use() {
        let max_16k = 16 << 10;
        let fits = |c: CoopConfig, groups| {
            fit(c, max_16k, |c| Ok((double_buffered(c, 75, groups), ()))).unwrap().map(|(_, db, ())| db)
        };
        // 64×64 takes 13 824 bytes with one buffer and 23 552 with two.
        assert_eq!(fits(CoopConfig::C64X64, CROWDED), Some(false));
        assert_eq!(fits(CoopConfig::C64X64, CROWDED - 1), None);
        assert_eq!(fits(CoopConfig::C16X32, 1), Some(true));
        for bm in [0, 48, u32::MAX] {
            assert_eq!(fits(CoopConfig { bm, ..CoopConfig::C64X64 }, 1), None);
            assert_eq!(fits(CoopConfig { bn: bm, ..CoopConfig::C64X64 }, 1), None);
        }
    }
}
