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
    /// 64×128 tiles, depth 16, 4×8 per thread, 256 threads.
    pub const MEDIUM: Self = Self { bm: 64, bn: 128, bk: 16, tm: 4, tn: 8 };
    /// 64×64 tiles, depth 16, 4×4 per thread, 256 threads.
    pub const SMALL: Self = Self { bm: 64, bn: 64, bk: 16, tm: 4, tn: 4 };
    /// 64×64 tiles, depth 8, 8×4 per thread, 128 threads (~8.1 KiB padded): fallback for 16 KiB devices.
    pub(crate) const SMALL_16K: Self = Self { bm: 64, bn: 64, bk: 8, tm: 8, tn: 4 };
    /// 64×128 tiles, depth 8, 8×8 per thread, 128 threads (12,416 B padded): `BN = 128` fallback for wide-`N`
    /// grids (`ceil(N / 64) > 65_535`) on 16/32 KiB workgroup-storage devices.
    pub(crate) const WIDE_16K: Self = Self { bm: 64, bn: 128, bk: 8, tm: 8, tn: 8 };
    /// 32×128 tiles, depth 32, 4×4 per thread, 256 threads (40.5 KiB padded): `M <= 32`.
    pub const ROWS32: Self = Self { bm: 32, bn: 128, bk: 32, tm: 4, tn: 4 };
    /// 16×128 tiles, depth 32, 4×4 per thread, 128 threads (36.5 KiB padded): `M <= 16`.
    pub const ROWS16: Self = Self { bm: 16, bn: 128, bk: 32, tm: 4, tn: 4 };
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

/// Picks a tile config from the problem size and the device's workgroup memory.
pub fn pick_config(ctx: &GpuContext, d: &GemmDesc) -> TileConfig {
    pick_config_for(ctx.caps().max_workgroup_storage, d)
}

pub(crate) fn pick_config_for(max_wg: u32, d: &GemmDesc) -> TileConfig {
    const MAX_WG: usize = 65_535;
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
        if d.n > 64 && d.n.div_ceil(128) <= MAX_WG && TileConfig::ROWS16.workgroup_bytes() <= max_wg {
            return TileConfig::ROWS16;
        }
    }
    let large = if d.k >= 32 && TileConfig::LARGE_BK16.workgroup_bytes() <= max_wg {
        TileConfig::LARGE_BK16
    } else {
        TileConfig::LARGE
    };
    for cfg in [large, TileConfig::MEDIUM] {
        let (bm, bn) = (cfg.bm as usize, cfg.bn as usize);
        let groups = d.m.div_ceil(bm).saturating_mul(d.n.div_ceil(bn)).saturating_mul(batch);
        let row_waste = d.m.div_ceil(bm).saturating_mul(bm) as f64 / d.m.max(1) as f64;
        if groups >= 64 && row_waste <= 1.25 && cfg.workgroup_bytes() <= max_wg {
            return cfg;
        }
    }
    if d.m <= 32 {
        let cfg = if (d.n <= 32 || d.n.div_ceil(32).saturating_mul(batch) < 128) && d.n.div_ceil(32) <= MAX_WG
        {
            Some(TileConfig::COMPACT_32X32)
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
    let small_groups = d.m.div_ceil(64).saturating_mul(d.n.div_ceil(64)).saturating_mul(batch);
    if small_groups < 80 {
        let cfg = if d.n <= 64 {
            TileConfig::COMPACT_32X16
        } else if d.k >= 64 && d.k.is_multiple_of(32) && POINTWISE.workgroup_bytes() <= max_wg {
            POINTWISE
        } else {
            TileConfig::COMPACT_32X32
        };
        if cfg.workgroup_bytes() <= max_wg {
            return cfg;
        }
    }
    if d.n.div_ceil(64) > MAX_WG && TileConfig::WIDE_16K.workgroup_bytes() <= max_wg {
        return TileConfig::WIDE_16K;
    }
    if TileConfig::SMALL.workgroup_bytes() <= max_wg { TileConfig::SMALL } else { TileConfig::SMALL_16K }
}

/// [`pick_config`] for forward convolutions, adding [`TileConfig::ROWS16`] / [`TileConfig::ROWS32`] for small `M`
/// and compact `32×16` / `32×32` tiles for small spatial planes (`N <= 32`).
pub fn pick_config_conv(ctx: &GpuContext, d: &GemmDesc) -> TileConfig {
    const MAX_WG: usize = 65_535;
    let max_wg = ctx.caps().max_workgroup_storage;
    let batch = d.batch.0.saturating_mul(d.batch.1);
    let narrow = match d.m {
        0..=16 => Some(TileConfig::ROWS16),
        17..=32 => Some(TileConfig::ROWS32),
        _ => None,
    };
    if let Some(cfg) = narrow
        && d.n.div_ceil(cfg.bn as usize).saturating_mul(batch) >= 64
        && cfg.workgroup_bytes() <= max_wg
    {
        return cfg;
    }
    if d.m > 16 && d.m.div_ceil(32) <= MAX_WG {
        if d.n <= 16 && TileConfig::COMPACT_32X16.workgroup_bytes() <= max_wg {
            return TileConfig::COMPACT_32X16;
        }
        if d.n <= 32 && TileConfig::COMPACT_32X32.workgroup_bytes() <= max_wg {
            return TileConfig::COMPACT_32X32;
        }
    }
    // Preserve `SMALL` for regular mid-size conv grids where `spatial_tile` and `halo` expect it.
    let large = if d.k >= 32 && TileConfig::LARGE_BK16.workgroup_bytes() <= max_wg {
        TileConfig::LARGE_BK16
    } else {
        TileConfig::LARGE
    };
    for cfg in [large, TileConfig::MEDIUM] {
        let (bm, bn) = (cfg.bm as usize, cfg.bn as usize);
        let groups = d.m.div_ceil(bm).saturating_mul(d.n.div_ceil(bn)).saturating_mul(batch);
        let row_waste = d.m.div_ceil(bm).saturating_mul(bm) as f64 / d.m.max(1) as f64;
        if groups >= 64 && row_waste <= 1.25 && cfg.workgroup_bytes() <= max_wg {
            return cfg;
        }
    }
    if TileConfig::SMALL.workgroup_bytes() <= max_wg { TileConfig::SMALL } else { TileConfig::SMALL_16K }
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

/// Forward-only choice for one 1×1 projection over one image, including
/// a channel concatenation. Implicit convolutions keep their split plan.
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
        pick_config_conv(ctx, d)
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
            assert_eq!(pick_config_for(max_wg, &b24_n32), TileConfig::COMPACT_32X32);
            let b24_n48 = GemmDesc::new(24, 48, 64, false, false, 256);
            assert_eq!(pick_config_for(max_wg, &b24_n48), TileConfig::COMPACT_32X64);
        }
    }
}
