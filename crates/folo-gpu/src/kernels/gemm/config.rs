//! GEMM descriptors, batch stride layouts, and tile configuration selection.

use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::elementwise::UnaryOp;

/// Bias added in the epilogue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GemmBias {
    /// No bias.
    #[default]
    None,
    /// `bias[row]` (one per output row, e.g. a conv output channel).
    Row,
    /// `bias[col]` (one per output column, e.g. a linear layer's feature).
    Col,
}

/// Element offset plus strides for a two-level batch index `(b1, b2)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchStrides {
    /// Element offset of batch `(0, 0)`.
    pub offset: usize,
    /// Stride (elements) for the outer batch index.
    pub outer: usize,
    /// Stride (elements) for the inner batch index.
    pub inner: usize,
}

impl BatchStrides {
    /// Contiguous matrices of `size` elements, outer batch only.
    pub fn packed(size: usize) -> Self {
        Self { offset: 0, outer: size, inner: 0 }
    }

    pub(crate) fn aligned4(&self) -> bool {
        self.offset.is_multiple_of(4) && self.outer.is_multiple_of(4) && self.inner.is_multiple_of(4)
    }
}

/// A full GEMM description. Matrices are row-major with leading dimensions `lda`, `ldb`, `ldc`.
#[derive(Clone, Debug)]
pub struct GemmDesc {
    /// Rows of `C`.
    pub m: usize,
    /// Columns of `C`.
    pub n: usize,
    /// Reduction length.
    pub k: usize,
    /// `A` is stored transposed (`K × M`).
    pub trans_a: bool,
    /// `B` is stored transposed (`N × K`).
    pub trans_b: bool,
    /// Leading dimension of `A` as stored.
    pub lda: usize,
    /// Leading dimension of `B` as stored.
    pub ldb: usize,
    /// Leading dimension of `C`.
    pub ldc: usize,
    /// Batch counts `(outer, inner)`; `(1, 1)` for a single GEMM.
    pub batch: (usize, usize),
    /// Batch addressing of `A`.
    pub a: BatchStrides,
    /// Batch addressing of `B`.
    pub b: BatchStrides,
    /// Batch addressing of `C`.
    pub c: BatchStrides,
    /// Batch addressing of the bias.
    pub bias_strides: BatchStrides,
    /// Scale applied to `A · B`.
    pub alpha: f32,
    /// Bias kind.
    pub bias: GemmBias,
    /// Activation applied last.
    pub act: UnaryOp,
    /// Storage type of `A`, `B`, bias and `C` (accumulation is always f32).
    pub dtype: DType,
}

impl GemmDesc {
    /// A plain packed `M × K · K × N` GEMM (optionally batched with packed matrices).
    pub fn new(m: usize, n: usize, k: usize, trans_a: bool, trans_b: bool, batch: usize) -> Self {
        Self {
            m,
            n,
            k,
            trans_a,
            trans_b,
            lda: if trans_a { m } else { k },
            ldb: if trans_b { k } else { n },
            ldc: n,
            batch: (batch, 1),
            a: BatchStrides::packed(m.saturating_mul(k)),
            b: BatchStrides::packed(k.saturating_mul(n)),
            c: BatchStrides::packed(m.saturating_mul(n)),
            bias_strides: BatchStrides::default(),
            alpha: 1.0,
            bias: GemmBias::None,
            act: UnaryOp::Identity,
            dtype: DType::F32,
        }
    }

    /// Floating-point operations (`2 · M · N · K` per batch).
    pub fn flops(&self) -> f64 {
        2.0 * self.m as f64 * self.n as f64 * self.k as f64 * (self.batch.0 * self.batch.1) as f64
    }
}

/// Tile configuration (exposed for benchmarks; [`super::gemm`] picks one automatically).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileConfig {
    /// Tile rows.
    pub bm: u32,
    /// Tile columns.
    pub bn: u32,
    /// Tile depth.
    pub bk: u32,
    /// Rows per thread (multiple of 4).
    pub tm: u32,
    /// Columns per thread (multiple of 4).
    pub tn: u32,
}

impl TileConfig {
    /// 128×128 tiles, depth 16, 8×8 outputs per thread, 256 threads (~32.3 KiB padded).
    pub const LARGE_BK16: Self = Self { bm: 128, bn: 128, bk: 16, tm: 8, tn: 8 };
    /// 128×128 tiles, depth 8, 8×8 outputs per thread, 256 threads (~16.1 KiB padded).
    pub const LARGE: Self = Self { bm: 128, bn: 128, bk: 8, tm: 8, tn: 8 };
    /// 64×128 tiles, depth 16, 8×8 per thread, 128 threads.
    pub const MEDIUM: Self = Self { bm: 64, bn: 128, bk: 16, tm: 8, tn: 8 };
    /// 64×64 tiles, depth 16, 8×4 per thread, 128 threads (16.3 KiB padded).
    pub const SMALL: Self = Self { bm: 64, bn: 64, bk: 16, tm: 8, tn: 4 };
    /// 64×64 tiles, depth 8, 8×4 per thread, 128 threads (~8.1 KiB padded): fallback for 16 KiB devices.
    pub(crate) const SMALL_16K: Self = Self { bm: 64, bn: 64, bk: 8, tm: 8, tn: 4 };
    /// 64×128 tiles, depth 8, 8×8 per thread, 128 threads (12,416 B padded): `BN = 128` fallback for wide-`N`
    /// grids (`ceil(N / 64) > 65_535`) on 16/32 KiB workgroup-storage devices.
    pub(crate) const WIDE_16K: Self = Self { bm: 64, bn: 128, bk: 8, tm: 8, tn: 8 };
    /// 32×128 tiles, depth 16, 4×8 per thread, 128 threads (20.3 KiB padded): `M <= 32`.
    pub const ROWS32: Self = Self { bm: 32, bn: 128, bk: 16, tm: 4, tn: 8 };
    /// 16×64 tiles, depth 32, 4×4 per thread, 64 threads (20.5 KiB padded): `M <= 16`.
    pub const ROWS16: Self = Self { bm: 16, bn: 64, bk: 32, tm: 4, tn: 4 };
    /// 32×64 tiles, depth 32, 8×4 per thread, 64 threads (24.5 KiB padded): grids too small to fill the GPU with
    /// wider tiles, and `N` just past a multiple of 128.
    pub const DEEP: Self = Self { bm: 32, bn: 64, bk: 32, tm: 8, tn: 4 };
    /// 32×64 tiles, depth 16, 4×4 per thread, 128 threads (~12.5 KiB padded): medium low-occupancy grids.
    pub(crate) const COMPACT_32X64: Self = Self { bm: 32, bn: 64, bk: 16, tm: 4, tn: 4 };
    /// 32×32 tiles, depth 16, 4×4 per thread, 64 threads (~8.4 KiB padded): low-occupancy grids.
    pub(crate) const COMPACT_32X32: Self = Self { bm: 32, bn: 32, bk: 16, tm: 4, tn: 4 };
    /// 32×16 tiles, depth 16, 4×4 per thread, 32 threads (~6.4 KiB padded): narrow-N grids.
    pub(crate) const COMPACT_32X16: Self = Self { bm: 32, bn: 16, bk: 16, tm: 4, tn: 4 };
    /// 16×32 tiles, depth 32, 4×4 per thread, 32 threads (~12.8 KiB padded): thin-M (`M <= 16`) grids.
    pub(crate) const COMPACT_16X32_BK32: Self = Self { bm: 16, bn: 32, bk: 32, tm: 4, tn: 4 };
    /// 16×32 tiles, depth 16, 4×4 per thread, 32 threads (~6.4 KiB padded): thin-M (`M <= 16`) low-K grids.
    pub(crate) const COMPACT_16X32: Self = Self { bm: 16, bn: 32, bk: 16, tm: 4, tn: 4 };

    pub(crate) fn threads(&self) -> u32 {
        (self.bm / self.tm) * (self.bn / self.tn)
    }

    /// Upper bound on workgroup storage bytes including +1 scalar bank-conflict row padding on `As` and `Bs`.
    pub(crate) fn workgroup_bytes(&self) -> u32 {
        2 * self.bk * (self.bm + 1 + self.bn + 1) * 4
    }

    /// Whether the generator supports this configuration.
    pub fn valid(&self) -> bool {
        let Self { bm, bn, bk, tm, tn } = *self;
        if [bm, bn, bk, tm, tn].iter().any(|&d| d == 0 || d > 256)
            || !bm.is_multiple_of(tm)
            || !bn.is_multiple_of(tn)
            || !tm.is_multiple_of(4)
            || !tn.is_multiple_of(4)
            || !bk.is_multiple_of(4)
        {
            return false;
        }
        let t = self.threads();
        t <= 256
            && [bk / 4, bk, bm / 4, bn / 4, bm, bn].iter().all(|&d| t.is_multiple_of(d))
            && (bm * bk / 4).is_multiple_of(t)
            && (bn * bk / 4).is_multiple_of(t)
    }
}

/// Fails unless `cfg` is [`TileConfig::valid`] and fits the device's workgroup memory.
pub(crate) fn check_config(ctx: &GpuContext, cfg: TileConfig) -> Result<()> {
    shape_error_if!(
        !cfg.valid() || cfg.workgroup_bytes() > ctx.caps().max_workgroup_storage,
        format!("invalid GEMM tile config {cfg:?} for this device")
    );
    Ok(())
}

/// Most workgroups a dispatch may have along one axis.
const MAX_WG: usize = 65_535;

/// Picks a tile config from the problem size and the device's workgroup memory.
pub fn pick_config(ctx: &GpuContext, d: &GemmDesc) -> TileConfig {
    pick_config_for(ctx.caps().max_workgroup_storage, d)
}

pub(crate) fn pick_config_for(max_wg: u32, d: &GemmDesc) -> TileConfig {
    let batch = d.batch.0.saturating_mul(d.batch.1);
    if d.m <= 16 {
        if (d.n <= 64 || d.n.div_ceil(32).saturating_mul(batch) <= 256) && d.n.div_ceil(32) <= MAX_WG {
            let cfg = if d.k >= 32 && TileConfig::COMPACT_16X32_BK32.workgroup_bytes() <= max_wg {
                TileConfig::COMPACT_16X32_BK32
            } else {
                TileConfig::COMPACT_16X32
            };
            if cfg.workgroup_bytes() <= max_wg {
                return cfg;
            }
        }
        if d.n > 64 && d.n.div_ceil(64) <= MAX_WG && TileConfig::ROWS16.workgroup_bytes() <= max_wg {
            return TileConfig::ROWS16;
        }
    }
    let deep = d.k >= 32 && deep_fits(max_wg, d);
    // F16 moves half the bytes, so it gains less from fewer, busier threads.
    let f16 = d.dtype == DType::F16;
    let medium = TileConfig { tm: if f16 { 4 } else { 8 }, ..TileConfig::MEDIUM };
    // Deep tiles read a stored row of `K` in longer runs. With `K` across the rows of both operands, wide ones do.
    let min_medium = if deep && (d.trans_b || !d.trans_a) { 128 } else { 64 };
    for (cfg, min_groups) in [(large_tile(max_wg, d.k), 64), (medium, min_medium)] {
        if grid(d, cfg) >= min_groups && !wasteful(d.m, cfg.bm) && cfg.workgroup_bytes() <= max_wg {
            let narrow = if f16 { d.n <= 64 } else { wasteful(d.n, cfg.bn) };
            return if deep && narrow { TileConfig::DEEP } else { cfg };
        }
    }
    let pointwise = d.k >= 64 && POINTWISE.workgroup_bytes() <= max_wg;
    if d.m <= 32 {
        let cfg = if (d.n <= 32 || d.n.div_ceil(32).saturating_mul(batch) < 128) && d.n.div_ceil(32) <= MAX_WG
        {
            Some(if pointwise { POINTWISE } else { TileConfig::COMPACT_32X32 })
        } else if deep && d.k >= 128 {
            Some(TileConfig::DEEP)
        } else if (d.n <= 64 || d.n.div_ceil(64).saturating_mul(batch) < 256) && d.n.div_ceil(64) <= MAX_WG {
            Some(TileConfig::COMPACT_32X64)
        } else if d.n.div_ceil(128) <= MAX_WG && TileConfig::ROWS32.workgroup_bytes() <= max_wg {
            Some(TileConfig::ROWS32)
        } else {
            None
        };
        if let Some(cfg) = cfg
            && cfg.workgroup_bytes() <= max_wg
        {
            return cfg;
        }
    }
    let units = grid(d, TileConfig::MEDIUM);
    let small = if d.n <= 64 { units < 80 && (units < 24 || d.k < 128) } else { units < 24 };
    if small || (!deep && grid(d, TileConfig::SMALL) < 80) {
        let cfg = if d.n <= 64 {
            TileConfig::COMPACT_32X16
        } else if pointwise {
            POINTWISE
        } else {
            TileConfig::COMPACT_32X32
        };
        if cfg.workgroup_bytes() <= max_wg {
            return cfg;
        }
    }
    if deep {
        return TileConfig::DEEP;
    }
    if d.n.div_ceil(64) > MAX_WG && TileConfig::WIDE_16K.workgroup_bytes() <= max_wg {
        return TileConfig::WIDE_16K;
    }
    if TileConfig::SMALL.workgroup_bytes() <= max_wg { TileConfig::SMALL } else { TileConfig::SMALL_16K }
}

/// Whether tiles of `cfg` cover an `m × n` output with no more workgroups along an axis than a dispatch may have.
pub(crate) fn covers(cfg: TileConfig, m: usize, n: usize) -> bool {
    m.div_ceil(cfg.bm as usize).max(n.div_ceil(cfg.bn as usize)) <= MAX_WG
}

/// Whether the device has the memory for [`TileConfig::DEEP`] and can dispatch enough of these small tiles.
fn deep_fits(max_wg: u32, d: &GemmDesc) -> bool {
    covers(TileConfig::DEEP, d.m, d.n) && TileConfig::DEEP.workgroup_bytes() <= max_wg
}

/// Workgroups of `d` over all batches.
fn grid(d: &GemmDesc, cfg: TileConfig) -> usize {
    let tiles = d.m.div_ceil(cfg.bm as usize).saturating_mul(d.n.div_ceil(cfg.bn as usize));
    tiles.saturating_mul(d.batch.0.saturating_mul(d.batch.1))
}

/// Whether tiles of `tile` cover over 1.25 times `len`.
fn wasteful(len: usize, tile: u32) -> bool {
    len.div_ceil(tile as usize).saturating_mul(tile as usize) as f64 > 1.25 * len as f64
}

fn large_tile(max_wg: u32, k: usize) -> TileConfig {
    if k >= 32 && TileConfig::LARGE_BK16.workgroup_bytes() <= max_wg {
        TileConfig::LARGE_BK16
    } else {
        TileConfig::LARGE
    }
}

/// [`pick_config`] for convolutions and their input gradients: narrower tiles for small `M` or an `M` that leaves
/// wider ones partly empty, and compact `32×16` / `32×32` tiles for small spatial planes (`N <= 32`).
pub fn pick_config_conv(ctx: &GpuContext, d: &GemmDesc) -> TileConfig {
    pick_config_conv_for(ctx.caps().max_workgroup_storage, d, true)
}

fn pick_config_conv_for(max_wg: u32, d: &GemmDesc, large: bool) -> TileConfig {
    let fits = |cfg: TileConfig| cfg.workgroup_bytes() <= max_wg;
    // Only 128-row tiles cover this many rows.
    let tall = large_tile(max_wg, d.k);
    if d.m.div_ceil(64) > MAX_WG && fits(tall) {
        return tall;
    }
    if d.m > 16 && d.m.div_ceil(32) <= MAX_WG {
        if d.n <= 16 && fits(TileConfig::COMPACT_32X16) {
            return TileConfig::COMPACT_32X16;
        }
        if d.n <= 32 && fits(TileConfig::COMPACT_32X32) {
            return TileConfig::COMPACT_32X32;
        }
    }
    // Below about 24 groups of 64×128, the 64-column tiles put more threads to work.
    let units = grid(d, TileConfig::MEDIUM);
    if units >= 24 && d.n > 64 {
        let wide = if d.m <= 16 && d.n.div_ceil(64) <= MAX_WG && fits(TileConfig::ROWS16) {
            TileConfig::ROWS16
        } else if (d.m <= 32 || wasteful(d.m, 64)) && fits(TileConfig::ROWS32) {
            TileConfig::ROWS32
        } else {
            let cfg = large_tile(max_wg, d.k);
            if large && grid(d, cfg) >= 64 && !wasteful(d.m, cfg.bm) && fits(cfg) {
                cfg
            } else {
                TileConfig::MEDIUM
            }
        };
        if fits(wide) {
            return wide;
        }
    }
    if d.n.div_ceil(64) > MAX_WG && fits(TileConfig::WIDE_16K) {
        TileConfig::WIDE_16K
    } else if (d.m <= 32 || units < 8) && fits(TileConfig::COMPACT_32X64) {
        TileConfig::COMPACT_32X64
    } else if fits(TileConfig::SMALL) {
        TileConfig::SMALL
    } else {
        TileConfig::SMALL_16K
    }
}

/// Tile of a product whose `K` is short or strides over whole planes: [`POINTWISE`] below `square` groups of
/// 64×128, [`TileConfig::DEEP`] below `deep`, else the convolution tile (`large` allows the 128×128 ones).
fn pick_config_deep_first(max_wg: u32, d: &GemmDesc, square: usize, deep: usize, large: bool) -> TileConfig {
    let units = grid(d, TileConfig::MEDIUM);
    if d.k >= 32 && units < square && POINTWISE.workgroup_bytes() <= max_wg {
        POINTWISE
    } else if d.k >= 32 && units < deep && deep_fits(max_wg, d) {
        TileConfig::DEEP
    } else {
        pick_config_conv_for(max_wg, d, large)
    }
}

/// Tile of a forward 1×1 convolution.
fn pick_config_pointwise_for(max_wg: u32, d: &GemmDesc) -> TileConfig {
    let (f16, wide_plane) = (d.dtype == DType::F16, d.n >= 4096);
    let deep = match (f16, wide_plane) {
        (true, _) => 128,
        (_, true) => 64,
        _ if wasteful(d.n, 128) => usize::MAX,
        _ => 256,
    };
    pick_config_deep_first(max_wg, d, 33, deep, f16 || !wide_plane)
}

/// Tile of a 1×1 convolution's input gradient, whose `A` is the transposed weight.
pub(crate) fn pointwise_dx_config(ctx: &GpuContext, d: &GemmDesc) -> TileConfig {
    pick_config_pointwise_dx_for(ctx.caps().max_workgroup_storage, d)
}

fn pick_config_pointwise_dx_for(max_wg: u32, d: &GemmDesc) -> TileConfig {
    let f16 = d.dtype == DType::F16;
    let small = f16 && d.m > 32 && (64..512).contains(&grid(d, TileConfig::MEDIUM));
    if small && TileConfig::SMALL.workgroup_bytes() <= max_wg {
        TileConfig::SMALL
    } else {
        pick_config_deep_first(max_wg, d, 64, 0, f16)
    }
}

/// Tile of one phase of a strided convolution's input gradient, where `K` holds only the taps of that phase.
pub(crate) fn phase_dx_config(ctx: &GpuContext, d: &GemmDesc) -> TileConfig {
    pick_config_deep_first(ctx.caps().max_workgroup_storage, d, 24, 128, false)
}

// A 20×20 feature grid with 256 filters occupies just 7 × 4 workgroups
// at 64×64. With 32×32 it occupies 13 × 8. Double the depth per tile to
// halve the number of barriers while keeping shared memory almost flat.
// Each thread still accumulates 4×4 values, in the original K order.
const POINTWISE: TileConfig = TileConfig { bm: 32, bn: 32, bk: 32, tm: 4, tn: 4 };

// One warp per tile on small detector maps. For a 128-channel projection
// at 20×20 this gives 100 groups instead of 14 (identity) or 52 (SiLU).
const NARROW: TileConfig = TileConfig { bn: 16, ..POINTWISE };

fn compact_projection(d: &GemmDesc, vendor: u32, backend: &str, storage: u32) -> Option<TileConfig> {
    if vendor != 0x10de
        || backend != "Vulkan"
        || d.batch != (1, 1)
        || d.bias != GemmBias::Row
        || !(64..=512).contains(&d.m)
        || !d.m.is_multiple_of(16)
        || !(64..=1024).contains(&d.k)
        || !d.k.is_multiple_of(32)
        || !(128..=6400).contains(&d.n)
        || !d.n.is_multiple_of(4)
    {
        return None;
    }
    let narrow_act = match d.act {
        UnaryOp::Identity => true,
        UnaryOp::Silu => d.k < 128 || d.n % 32 == 16,
        _ => false,
    };
    if d.n <= 400
        && d.m <= 256
        && d.m.is_multiple_of(32)
        && d.k <= 512
        && narrow_act
        && storage >= NARROW.workgroup_bytes()
    {
        return Some(NARROW);
    }
    (d.act == UnaryOp::Silu
        && d.k >= 128
        && d.m.div_ceil(64) * d.n.div_ceil(64) <= 100
        && storage >= POINTWISE.workgroup_bytes())
    .then_some(POINTWISE)
}

/// Tile of a forward 1×1 convolution, including one over a channel concatenation. Inference has a finer choice
/// for one projection over one image.
pub(crate) fn pointwise_config(ctx: &GpuContext, d: &GemmDesc) -> TileConfig {
    if !folo_core::is_grad_enabled()
        && let Some(tile) = compact_projection(
            d,
            ctx.summary().vendor,
            &ctx.summary().backend,
            ctx.caps().max_workgroup_storage,
        )
    {
        tile
    } else {
        pick_config_pointwise_for(ctx.caps().max_workgroup_storage, d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_projection_targets_underfilled_single_image_grids() {
        let d = GemmDesc {
            bias: GemmBias::Row,
            act: UnaryOp::Silu,
            ..GemmDesc::new(256, 640, 512, false, false, 1)
        };
        let fits = |desc: GemmDesc| {
            compact_projection(&desc, 0x10de, "Vulkan", POINTWISE.workgroup_bytes()) == Some(POINTWISE)
        };
        assert!(POINTWISE.valid());
        assert!(fits(d.clone()));
        assert!(fits(GemmDesc { m: 64, n: 6400, k: 192, ..d.clone() }));
        assert!(fits(GemmDesc { m: 384, n: 400, k: 768, ..d.clone() }));
        assert!(fits(GemmDesc { m: 512, n: 400, k: 1024, ..d.clone() }));
        assert!(!fits(GemmDesc { m: 528, n: 400, k: 512, ..d.clone() }));
        assert!(!fits(GemmDesc { m: 384, n: 400, k: 1056, ..d.clone() }));
        assert_eq!(compact_projection(&d, 0x1002, "Vulkan", 32768), None);
        assert_eq!(compact_projection(&d, 0x10de, "Dx12", 32768), None);
        assert_eq!(compact_projection(&d, 0x10de, "Vulkan", POINTWISE.workgroup_bytes() - 1), None);
        assert!(!fits(GemmDesc { batch: (2, 1), ..d.clone() }));
        assert!(!fits(GemmDesc { batch: (1, 2), ..d.clone() }));
        assert!(!fits(GemmDesc { k: 129, ..d.clone() }));
        assert!(!fits(GemmDesc { k: 64, ..d.clone() }));
        assert!(!fits(GemmDesc { n: 399, ..d.clone() }));
        assert!(!fits(GemmDesc { n: 1604, ..d.clone() }));
        assert!(!fits(GemmDesc { act: UnaryOp::Identity, ..d.clone() }));
        assert!(!fits(GemmDesc { bias: GemmBias::None, ..d }));
    }

    #[test]
    fn narrow_projection_only_for_small_aligned_inference_grids() {
        assert!(NARROW.valid());
        assert_eq!(NARROW.threads(), 32);
        assert_eq!(NARROW.workgroup_bytes(), 12_800);
        assert_eq!(POINTWISE.workgroup_bytes(), 16_896);

        let d = GemmDesc { bias: GemmBias::Row, ..GemmDesc::new(128, 400, 256, false, false, 1) };
        let at = |g: &GemmDesc, storage: u32| compact_projection(g, 0x10de, "Vulkan", storage);
        let tile = |g: GemmDesc| at(&g, POINTWISE.workgroup_bytes());

        // Identity stays on NARROW across both half-tile and non-half-tile grids at >= 12,800 B.
        for g in [
            d.clone(),
            GemmDesc { n: 128, k: 64, m: 64, ..d.clone() },
            GemmDesc { n: 260, k: 128, ..d.clone() },
            GemmDesc { n: 280, ..d.clone() },
            GemmDesc { n: 384, ..d.clone() },
        ] {
            assert_eq!(at(&g, 12_800), Some(NARROW));
            assert_eq!(at(&g, 12_799), None);
        }
        for other in [
            GemmDesc { n: 124, ..d.clone() },
            GemmDesc { n: 399, ..d.clone() },
            GemmDesc { n: 404, ..d.clone() },
            GemmDesc { m: 80, ..d.clone() },
            GemmDesc { m: 288, ..d.clone() },
            GemmDesc { k: 80, ..d.clone() },
            GemmDesc { k: 544, ..d.clone() },
            GemmDesc { batch: (2, 1), ..d.clone() },
            GemmDesc { batch: (1, 2), ..d.clone() },
            GemmDesc { bias: GemmBias::None, ..d.clone() },
            GemmDesc { act: UnaryOp::Relu, ..d.clone() },
        ] {
            assert_eq!(tile(other), None);
        }

        // Wide-K SiLU: half-tile grids (N % 32 == 16) pick NARROW at 12,800 B;
        // non-half-tile grids (e.g. N=260, 128, 280, 384) fall back to POINTWISE at 16,896 B.
        let silu = GemmDesc { act: UnaryOp::Silu, m: 256, k: 512, ..d };
        for n in [144, 240, 272, 400] {
            let g = GemmDesc { n, k: 128, m: 64, ..silu.clone() };
            assert_eq!(at(&g, 12_800), Some(NARROW));
            assert_eq!(at(&g, 12_799), None);
        }
        assert_eq!(at(&silu, 12_800), Some(NARROW));
        assert_eq!(at(&silu, 12_799), None);
        for n in [128, 260, 280, 384] {
            let g = GemmDesc { n, k: 128, m: 64, ..silu.clone() };
            assert_eq!(at(&g, 16_896), Some(POINTWISE));
            assert_eq!(at(&g, 16_895), None);
            assert_eq!(at(&g, 12_800), None);
        }

        // Low-K SiLU (K = 64, 96): selects NARROW even on non-half-tile grids like N = 260.
        for k in [64, 96] {
            for n in [128, 260, 280, 384] {
                let g = GemmDesc { n, k, m: 64, ..silu.clone() };
                assert_eq!(at(&g, 12_800), Some(NARROW));
                assert_eq!(at(&g, 12_799), None);
            }
            assert_eq!(tile(GemmDesc { n: 404, k, m: 64, ..silu.clone() }), None);
            assert_eq!(tile(GemmDesc { n: 240, k, m: 80, ..silu.clone() }), None);
        }

        // Exact 16,896 B fallback when wide-K SiLU exceeds NARROW bounds.
        for fallback in [
            GemmDesc { n: 404, ..silu.clone() },
            GemmDesc { k: 544, ..silu.clone() },
            GemmDesc { m: 288, ..silu.clone() },
            GemmDesc { m: 80, n: 240, k: 128, ..silu },
        ] {
            assert_eq!(at(&fallback, 16_896), Some(POINTWISE));
            assert_eq!(at(&fallback, 16_895), None);
            assert_eq!(at(&fallback, 12_800), None);
        }
    }

    #[test]
    fn conv_tiles_fit_every_device_and_dispatch_grid() {
        type Pick = fn(u32, &GemmDesc) -> TileConfig;
        let pickers: [(&str, Pick); 5] = [
            ("plain", pick_config_for),
            ("conv", |l, d| pick_config_conv_for(l, d, true)),
            ("pointwise", pick_config_pointwise_for),
            ("pointwise dX", pick_config_pointwise_dx_for),
            ("phase dX", |l, d| pick_config_deep_first(l, d, 24, 128, false)),
        ];
        for max_wg in [16_384u32, 32_768, 49_152] {
            for m in [1, 8, 16, 17, 32, 33, 64, 80, 96, 128, 160, 384, 512, 6416] {
                for n in [1, 16, 32, 33, 49, 64, 65, 400, 1600, 6400, 25_600, 409_600] {
                    for (k, batch) in [(16, 1), (64, 8), (576, 1), (1152, 16)] {
                        for dtype in [DType::F32, DType::F16] {
                            let d = GemmDesc { dtype, ..GemmDesc::new(m, n, k, false, false, batch) };
                            for (name, pick) in pickers {
                                let cfg = pick(max_wg, &d);
                                assert!(cfg.valid(), "{name} {d:?}: {cfg:?}");
                                assert!(cfg.workgroup_bytes() <= max_wg, "{name} {d:?}: {cfg:?}");
                                assert!(
                                    m.div_ceil(cfg.bm as usize).max(n.div_ceil(cfg.bn as usize)) <= 65_535
                                );
                            }
                        }
                    }
                }
            }
        }
        // A 64-column tile covers at most 64 × 65,535 = 4,194,240 columns, a 32-row tile half as many rows.
        let wide = [4_194_240, 4_194_241, 8_000_000].into_iter().flat_map(|n| [8, 24, 64].map(|m| (m, n)));
        let tall = [2_097_120, 2_097_121, 4_194_240, 4_194_241, 8_000_000]
            .into_iter()
            .flat_map(|m| [1, 8, 16, 48, 64, 160].map(|n| (m, n)));
        for (m, n) in wide.chain(tall) {
            for (max_wg, k) in
                [16_384u32, 32_768, 49_152].into_iter().flat_map(|w| [4, 27, 32, 64].map(|k| (w, k)))
            {
                // No tile with 128 rows fits in 16 KiB.
                if max_wg == 16_384 && m > 4_194_240 {
                    continue;
                }
                for dtype in [DType::F32, DType::F16] {
                    let d = GemmDesc { dtype, ..GemmDesc::new(m, n, k, false, false, 1) };
                    for (name, pick) in pickers {
                        let cfg = pick(max_wg, &d);
                        let grid = (m.div_ceil(cfg.bm as usize), n.div_ceil(cfg.bn as usize));
                        assert!(grid.0.max(grid.1) <= MAX_WG, "{name} {d:?} on {max_wg}: {cfg:?}");
                        assert!(cfg.workgroup_bytes() <= max_wg, "{name} {d:?}: {cfg:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn conv_tiles_follow_grid_size_and_row_waste() {
        let conv = |m, n, k, batch, dtype| {
            pick_config_conv_for(
                49_152,
                &GemmDesc { dtype, ..GemmDesc::new(m, n, k, false, false, batch) },
                true,
            )
        };
        for dt in [DType::F32, DType::F16] {
            assert_eq!(conv(64, 400, 576, 1, dt), TileConfig::COMPACT_32X64);
            assert_eq!(conv(128, 1600, 1152, 1, dt), TileConfig::MEDIUM); // 26 groups
            assert_eq!(conv(128, 1408, 1152, 1, dt), TileConfig::SMALL); // 22 groups
            assert_eq!(conv(128, 6400, 1152, 8, dt), TileConfig::LARGE_BK16);
            assert_eq!(conv(128, 6400, 27, 8, dt), TileConfig::LARGE);
            assert_eq!(conv(16, 6400, 144, 1, dt), TileConfig::ROWS16);
            assert_eq!(conv(32, 6400, 288, 1, dt), TileConfig::ROWS32);
            assert_eq!(conv(80, 6400, 720, 1, dt), TileConfig::ROWS32); // 128 rows would be 1.6 times 80
            assert_eq!(conv(160, 6400, 1440, 1, dt), TileConfig::MEDIUM);
            assert_eq!(conv(256, 49, 2304, 8, dt), TileConfig::SMALL); // one partly filled column of tiles
        }
        let pw = |m, n, k, batch, dtype| {
            pick_config_pointwise_for(
                49_152,
                &GemmDesc { dtype, ..GemmDesc::new(m, n, k, false, false, batch) },
            )
        };
        for dt in [DType::F32, DType::F16] {
            assert_eq!(pw(128, 400, 256, 1, dt), POINTWISE);
            assert_eq!(pw(128, 400, 256, 8, dt), TileConfig::DEEP);
            assert_eq!(pw(256, 1600, 256, 1, dt), TileConfig::DEEP);
            assert_eq!(pw(256, 1600, 256, 8, dt), TileConfig::LARGE_BK16);
        }
        assert_eq!(pw(128, 6400, 256, 8, DType::F32), TileConfig::MEDIUM);
        assert_eq!(pw(128, 6400, 256, 8, DType::F16), TileConfig::LARGE_BK16);
    }

    #[test]
    fn plain_tiles_follow_grid_size_and_operand_layout() {
        let pick = |m, n, k, ta, tb, batch, dtype| {
            pick_config_for(49_152, &GemmDesc { dtype, ..GemmDesc::new(m, n, k, ta, tb, batch) })
        };
        for dt in [DType::F32, DType::F16] {
            assert_eq!(pick(6416, 384, 384, false, true, 1, dt), TileConfig::LARGE_BK16);
            assert_eq!(pick(256, 2048, 512, false, true, 1, dt), TileConfig::DEEP); // 64 groups
            assert_eq!(pick(512, 512, 2048, false, true, 1, dt), TileConfig::DEEP); // 32 groups
            assert_eq!(pick(256, 384, 384, false, true, 1, dt), POINTWISE); // 12 groups
            assert_eq!(pick(32, 32_000, 512, false, true, 1, dt), TileConfig::DEEP);
            assert_eq!(pick(256, 64, 256, false, false, 96, dt), TileConfig::DEEP);
            assert_eq!(pick(384, 384, 6416, true, false, 1, dt), POINTWISE);
            // `K` runs across the rows of both operands.
            let medium = pick(384, 1536, 6416, true, false, 1, dt);
            assert_eq!((medium.bm, medium.bn, medium.bk), (64, 128, 16));
        }
        assert_eq!(pick(192, 6400, 192, false, false, 1, DType::F32), TileConfig::MEDIUM);
        assert_eq!(
            pick(192, 6400, 192, false, false, 1, DType::F16),
            TileConfig { tm: 4, ..TileConfig::MEDIUM }
        );
    }

    #[test]
    fn pick_config_respects_storage_limits_wide_n_and_batched_narrow_n() {
        assert!(TileConfig::WIDE_16K.valid());
        assert_eq!(TileConfig::WIDE_16K.workgroup_bytes(), 12_416);
        // Wide-N fallbacks must never exceed 65,535 workgroups on X across 16, 32, and 48 KiB adapters.
        for max_wg in [16_384u32, 32_768, 49_152] {
            for d in [
                GemmDesc::new(1, 4_194_241, 1, false, false, 1),
                GemmDesc::new(8, 3_000_000, 64, false, false, 1),
                GemmDesc::new(24, 5_000_000, 64, false, false, 1),
            ] {
                let cfg = pick_config_for(max_wg, &d);
                assert!(cfg.valid(), "max_wg={max_wg} {cfg:?}");
                assert!(cfg.workgroup_bytes() <= max_wg, "max_wg={max_wg} {cfg:?}");
                assert!(
                    d.n.div_ceil(cfg.bn as usize) <= 65_535,
                    "max_wg={max_wg} {d:?} -> {cfg:?} exceeds MAX_WG"
                );
            }
            // Batched narrow-N with M <= 32 must stay on compact tiles rather than overshooting to bn=128.
            let b16 = GemmDesc::new(16, 16, 64, false, false, 512);
            assert_eq!(pick_config_for(max_wg, &b16), TileConfig::COMPACT_16X32_BK32);
            let b16_n48 = GemmDesc::new(16, 48, 64, false, false, 512);
            assert_eq!(pick_config_for(max_wg, &b16_n48), TileConfig::COMPACT_16X32_BK32);
            let b24_n32 = GemmDesc::new(24, 32, 64, false, false, 256);
            let deep = if max_wg == 16_384 { TileConfig::COMPACT_32X32 } else { POINTWISE };
            assert_eq!(pick_config_for(max_wg, &b24_n32), deep);
            let b24_n48 = GemmDesc::new(24, 48, 64, false, false, 256);
            assert_eq!(pick_config_for(max_wg, &b24_n48), TileConfig::COMPACT_32X64);
        }
    }
}
