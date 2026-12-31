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
    /// 128×128 tiles, depth 8, 8×8 outputs per thread, 256 threads (16.5 KiB): the most rows and columns a dispatch
    /// can cover.
    pub const LARGE: Self = Self { bm: 128, bn: 128, bk: 8, tm: 8, tn: 8 };
    /// 64×128 tiles, depth 16, 8×8 per thread, 128 threads (25 KiB): large grids.
    pub const MEDIUM: Self = Self { bm: 64, bn: 128, bk: 16, tm: 8, tn: 8 };
    /// 64×64 tiles, depth 16, 8×4 per thread, 128 threads (17 KiB): small planes.
    pub const SMALL: Self = Self { bm: 64, bn: 64, bk: 16, tm: 8, tn: 4 };
    /// 64×64 tiles, depth 16, 8×8 per thread, 64 threads (17 KiB): products that wait on global memory.
    pub const SMALL_8X8: Self = Self { tn: 8, ..Self::SMALL };
    /// 64×64 tiles, depth 8, 8×4 per thread, 128 threads (8.5 KiB): fallback for 16 KiB devices.
    pub(crate) const SMALL_16K: Self = Self { bm: 64, bn: 64, bk: 8, tm: 8, tn: 4 };
    /// 64×128 tiles, depth 8, 8×8 per thread, 128 threads (12.5 KiB): `BN = 128` fallback for wide-`N`
    /// grids (`ceil(N / 64) > 65_535`) on 16/32 KiB workgroup-storage devices.
    pub(crate) const WIDE_16K: Self = Self { bm: 64, bn: 128, bk: 8, tm: 8, tn: 8 };
    /// 128×64 tiles, depth 8, 8×8 per thread, 128 threads (12.5 KiB): in place of `LARGE` on 16 KiB devices.
    pub(crate) const TALL_16K: Self = Self { bm: 128, bn: 64, bk: 8, tm: 8, tn: 8 };
    /// 32×128 tiles, depth 16, 4×8 per thread, 128 threads (21 KiB): `M <= 32`.
    pub const ROWS32: Self = Self { bm: 32, bn: 128, bk: 16, tm: 4, tn: 8 };
    /// 32×64 tiles, depth 16, 4×8 per thread, 64 threads (13 KiB): convolutions whose `M` leaves 64 rows partly empty.
    pub const HALF: Self = Self { bn: 64, ..Self::ROWS32 };
    /// 16×64 tiles, depth 32, 4×4 per thread, 64 threads (22 KiB): `M <= 16`.
    pub const ROWS16: Self = Self { bm: 16, bn: 64, bk: 32, tm: 4, tn: 4 };
    /// 32×64 tiles, depth 32, 8×4 per thread, 64 threads (26 KiB): grids too small to fill the GPU with
    /// wider tiles, and `N` just past a multiple of 128.
    pub const DEEP: Self = Self { bm: 32, bn: 64, bk: 32, tm: 8, tn: 4 };
    /// 32×64 tiles, depth 16, 4×4 per thread, 128 threads (13 KiB): medium low-occupancy grids.
    pub(crate) const COMPACT_32X64: Self = Self { bm: 32, bn: 64, bk: 16, tm: 4, tn: 4 };
    /// 32×32 tiles, depth 16, 4×4 per thread, 64 threads (9 KiB): low-occupancy grids.
    pub(crate) const COMPACT_32X32: Self = Self { bm: 32, bn: 32, bk: 16, tm: 4, tn: 4 };
    /// 32×16 tiles, depth 16, 4×4 per thread, 32 threads (7 KiB): narrow-N grids.
    pub(crate) const COMPACT_32X16: Self = Self { bm: 32, bn: 16, bk: 16, tm: 4, tn: 4 };
    /// 16×32 tiles, depth 32, 4×4 per thread, 32 threads (14 KiB): thin-M (`M <= 16`) grids.
    pub(crate) const COMPACT_16X32_BK32: Self = Self { bm: 16, bn: 32, bk: 32, tm: 4, tn: 4 };
    /// 16×32 tiles, depth 16, 4×4 per thread, 32 threads (7 KiB): thin-M (`M <= 16`) low-K grids.
    pub(crate) const COMPACT_16X32: Self = Self { bm: 16, bn: 32, bk: 16, tm: 4, tn: 4 };

    pub(crate) fn threads(&self) -> u32 {
        (self.bm / self.tm) * (self.bn / self.tn)
    }

    /// Upper bound on workgroup storage bytes: the rows of both tiles may be one `vec4` longer than their contents.
    pub(crate) fn workgroup_bytes(&self) -> u32 {
        2 * self.bk * (self.bm + 4 + self.bn + 4) * 4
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
            && [bk, bm / 4, bn / 4].iter().all(|&d| t.is_multiple_of(d))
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
    if let Some(tall) = tall_tile(max_wg, d.m) {
        return tall;
    }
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
    if grid(d, TileConfig::MEDIUM) >= 64 && !wasteful(d.m, 64) {
        let cfg = if !wasteful(d.n, 128) {
            TileConfig::MEDIUM
        } else if deep && wasteful(d.n, 64) {
            TileConfig::DEEP
        } else {
            TileConfig::SMALL_8X8
        };
        if cfg.workgroup_bytes() <= max_wg && covers(cfg, d.m, d.n) {
            return cfg;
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

/// A tile of 128 rows for more rows than the 64-row tiles of one dispatch cover.
fn tall_tile(max_wg: u32, m: usize) -> Option<TileConfig> {
    let large = TileConfig::LARGE.workgroup_bytes() <= max_wg;
    (m.div_ceil(64) > MAX_WG).then_some(if large { TileConfig::LARGE } else { TileConfig::TALL_16K })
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
pub(crate) fn wasteful(len: usize, tile: u32) -> bool {
    len.div_ceil(tile as usize).saturating_mul(tile as usize) as f64 > 1.25 * len as f64
}

/// [`pick_config`] for convolutions and their input gradients: narrower tiles for small `M` or an `M` that leaves
/// wider ones partly empty, and compact `32×16` / `32×32` tiles for small spatial planes (`N <= 32`).
pub fn pick_config_conv(ctx: &GpuContext, d: &GemmDesc) -> TileConfig {
    pick_config_conv_for(ctx.caps().max_workgroup_storage, d)
}

fn pick_config_conv_for(max_wg: u32, d: &GemmDesc) -> TileConfig {
    let fits = |cfg: TileConfig| cfg.workgroup_bytes() <= max_wg;
    if let Some(tall) = tall_tile(max_wg, d.m) {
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
    let units = grid(d, TileConfig::MEDIUM);
    if units >= 24 && d.n > 64 {
        let cfg = if d.m <= 16 {
            TileConfig::ROWS16
        } else if d.m <= 32 || wasteful(d.m, 64) {
            TileConfig::HALF
        } else if d.n < 4096 {
            TileConfig::SMALL
        } else {
            TileConfig::MEDIUM
        };
        let cfg = if covers(cfg, d.m, d.n) { cfg } else { TileConfig::MEDIUM };
        if fits(cfg) {
            return cfg;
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

/// Tile of a 1×1 convolution's input gradient, or of one phase of a strided convolution's.
pub(crate) fn sparse_config(ctx: &GpuContext, d: &GemmDesc) -> TileConfig {
    pick_config_sparse_for(ctx.caps().max_workgroup_storage, d)
}

/// Tile of a product that reads a new value of `B` for nearly every multiply-add of a thread, because `K` has no
/// overlapping windows: 1×1 convolutions and the phases of a strided input gradient. Fewer threads with more outputs
/// each wait less for that memory, and deep tiles keep more of them busy on a small grid.
fn pick_config_sparse_for(max_wg: u32, d: &GemmDesc) -> TileConfig {
    let fits = |cfg: TileConfig| cfg.workgroup_bytes() <= max_wg && covers(cfg, d.m, d.n);
    if d.k >= 32 && grid(d, TileConfig::MEDIUM) < 64 && fits(POINTWISE) {
        POINTWISE
    } else if d.m > 32 && !wasteful(d.m, 64) && d.n >= 1024 && fits(TileConfig::SMALL_8X8) {
        TileConfig::SMALL_8X8
    } else {
        pick_config_conv_for(max_wg, d)
    }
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
        pick_config_sparse_for(ctx.caps().max_workgroup_storage, d)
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
        assert_eq!(NARROW.workgroup_bytes(), 14_336);
        assert_eq!(POINTWISE.workgroup_bytes(), 18_432);

        let d = GemmDesc { bias: GemmBias::Row, ..GemmDesc::new(128, 400, 256, false, false, 1) };
        let at = |g: &GemmDesc, storage: u32| compact_projection(g, 0x10de, "Vulkan", storage);
        let tile = |g: GemmDesc| at(&g, POINTWISE.workgroup_bytes());

        // Identity stays on NARROW across both half-tile and non-half-tile grids at >= 14,336 B.
        for g in [
            d.clone(),
            GemmDesc { n: 128, k: 64, m: 64, ..d.clone() },
            GemmDesc { n: 260, k: 128, ..d.clone() },
            GemmDesc { n: 280, ..d.clone() },
            GemmDesc { n: 384, ..d.clone() },
        ] {
            assert_eq!(at(&g, 14_336), Some(NARROW));
            assert_eq!(at(&g, 14_335), None);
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

        // Wide-K SiLU: half-tile grids (N % 32 == 16) pick NARROW at 14,336 B;
        // non-half-tile grids (e.g. N=260, 128, 280, 384) fall back to POINTWISE at 18,432 B.
        let silu = GemmDesc { act: UnaryOp::Silu, m: 256, k: 512, ..d };
        for n in [144, 240, 272, 400] {
            let g = GemmDesc { n, k: 128, m: 64, ..silu.clone() };
            assert_eq!(at(&g, 14_336), Some(NARROW));
            assert_eq!(at(&g, 14_335), None);
        }
        assert_eq!(at(&silu, 14_336), Some(NARROW));
        assert_eq!(at(&silu, 14_335), None);
        for n in [128, 260, 280, 384] {
            let g = GemmDesc { n, k: 128, m: 64, ..silu.clone() };
            assert_eq!(at(&g, 18_432), Some(POINTWISE));
            assert_eq!(at(&g, 18_431), None);
            assert_eq!(at(&g, 14_336), None);
        }

        // Low-K SiLU (K = 64, 96): selects NARROW even on non-half-tile grids like N = 260.
        for k in [64, 96] {
            for n in [128, 260, 280, 384] {
                let g = GemmDesc { n, k, m: 64, ..silu.clone() };
                assert_eq!(at(&g, 14_336), Some(NARROW));
                assert_eq!(at(&g, 14_335), None);
            }
            assert_eq!(tile(GemmDesc { n: 404, k, m: 64, ..silu.clone() }), None);
            assert_eq!(tile(GemmDesc { n: 240, k, m: 80, ..silu.clone() }), None);
        }

        // Exact 18,432 B fallback when wide-K SiLU exceeds NARROW bounds.
        for fallback in [
            GemmDesc { n: 404, ..silu.clone() },
            GemmDesc { k: 544, ..silu.clone() },
            GemmDesc { m: 288, ..silu.clone() },
            GemmDesc { m: 80, n: 240, k: 128, ..silu },
        ] {
            assert_eq!(at(&fallback, 18_432), Some(POINTWISE));
            assert_eq!(at(&fallback, 18_431), None);
            assert_eq!(at(&fallback, 14_336), None);
        }
    }

    #[test]
    fn conv_tiles_fit_every_device_and_dispatch_grid() {
        type Pick = fn(u32, &GemmDesc) -> TileConfig;
        let pickers: [(&str, Pick); 3] =
            [("plain", pick_config_for), ("conv", pick_config_conv_for), ("sparse", pick_config_sparse_for)];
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
        let desc = |m, n, k, batch| GemmDesc::new(m, n, k, false, false, batch);
        let conv = |m, n, k, batch| pick_config_conv_for(49_152, &desc(m, n, k, batch));
        assert_eq!(conv(64, 400, 576, 1), TileConfig::COMPACT_32X64);
        assert_eq!(conv(128, 1600, 1152, 1), TileConfig::SMALL);
        assert_eq!(conv(128, 6400, 1152, 8), TileConfig::MEDIUM);
        assert_eq!(conv(16, 6400, 144, 1), TileConfig::ROWS16);
        assert_eq!(conv(32, 6400, 288, 1), TileConfig::HALF);
        assert_eq!(conv(80, 6400, 720, 1), TileConfig::HALF); // 128 rows would be 1.6 times 80
        assert_eq!(conv(160, 6400, 1440, 1), TileConfig::MEDIUM);
        assert_eq!(conv(256, 49, 2304, 8), TileConfig::SMALL); // one partly filled column of tiles
        let sparse = |m, n, k, batch| pick_config_sparse_for(49_152, &desc(m, n, k, batch));
        assert_eq!(sparse(128, 400, 256, 1), POINTWISE);
        assert_eq!(sparse(256, 1600, 256, 1), POINTWISE); // 52 groups of 64×128
        assert_eq!(sparse(128, 400, 256, 16), TileConfig::SMALL);
        assert_eq!(sparse(256, 1600, 256, 8), TileConfig::SMALL_8X8);
        assert_eq!(sparse(32, 6400, 64, 8), TileConfig::HALF);
    }

    #[test]
    fn plain_tiles_follow_grid_size_and_operand_layout() {
        let pick = |m, n, k, ta, tb, batch| pick_config_for(49_152, &GemmDesc::new(m, n, k, ta, tb, batch));
        assert_eq!(pick(6416, 384, 384, false, true, 1), TileConfig::MEDIUM);
        assert_eq!(pick(512, 512, 2048, false, true, 1), TileConfig::DEEP); // 32 groups
        assert_eq!(pick(256, 384, 384, false, true, 1), POINTWISE); // 12 groups
        assert_eq!(pick(32, 32_000, 512, false, true, 1), TileConfig::DEEP);
        assert_eq!(pick(400, 400, 64, false, true, 64), TileConfig::SMALL_8X8); // 512 columns for 400
        assert_eq!(pick(256, 80, 256, false, false, 96), TileConfig::DEEP); // 128 columns for 80
        assert_eq!(pick(384, 384, 6416, true, false, 1), POINTWISE);
        assert_eq!(pick(384, 1536, 6416, true, false, 1), TileConfig::MEDIUM);
    }

    #[test]
    fn pick_config_respects_storage_limits_wide_n_and_batched_narrow_n() {
        for cfg in [TileConfig::WIDE_16K, TileConfig::TALL_16K] {
            assert!(cfg.valid());
            assert_eq!(cfg.workgroup_bytes(), 12_800);
        }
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
