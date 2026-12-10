//! Split-K for implicit-GEMM convs: splits long-`K` layers with few output tiles into chunks writing f32 partial
//! slabs, then [`SPLIT_FINISH`] sums the slabs and applies bias and activation.

use std::fmt::Write as _;

use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::{UNARY_FN, prod};
use crate::pipeline::{Access, Kernel, KernelDef, Params, Source, Spec};
use crate::{DType, UnaryOp};

const TARGET_GROUPS: usize = 480;
const MIN_GROUPS: usize = 320;
const MIN_CHUNK_TILES: usize = 9;
const MAX_SPLITS: usize = 8;
const MAX_PARTIAL_ELEMS: usize = 16 << 20;
/// Minimum output volume worth paying a second `conv_split_finish` reduction pass for; smaller outputs launch
/// tiny finish grids (`<= 8` `vec4` workgroups) whose dispatch overhead outweighs split-K parallelism.
const MIN_SPLIT_OUT_ELEMS: usize = 8_000;

/// `(splits, chunk)` for an implicit-GEMM conv using [`MIN_CHUNK_TILES`].
pub(crate) fn plan(
    bk: usize,
    k: usize,
    tiles: usize,
    batch: usize,
    out_elems: usize,
    want: Option<usize>,
) -> (usize, usize) {
    let k_tiles = k.div_ceil(bk);
    let groups = tiles.saturating_mul(batch);
    let cap = MAX_SPLITS.min(k_tiles).min(MAX_PARTIAL_ELEMS / out_elems.max(1)).min(65535 / batch.max(1));
    let splits = match want {
        Some(s) => s.min(cap),
        None if groups >= MIN_GROUPS || out_elems < MIN_SPLIT_OUT_ELEMS => 1,
        None => TARGET_GROUPS.div_ceil(groups.max(1)).min(k_tiles / MIN_CHUNK_TILES).min(cap),
    }
    .max(1);
    if splits == 1 {
        return (1, k);
    }
    let chunk = k_tiles.div_ceil(splits) * bk;
    (k.div_ceil(chunk), chunk)
}

fn gen_split_finish(spec: &Spec) -> String {
    let (splits, vec) = (spec.get_u32("S", 2), spec.get_bool("VEC"));
    let (pt, yt, wide, out) = if vec {
        ("vec4<f32>", "vec4<T>", 4, "Y[i] = vec4<T>(unary4(ACT, v, pf(4u)));")
    } else {
        ("f32", "T", 1, "Y[i] = T(unary1(ACT, v, pf(4u)));")
    };
    let mut s = format!(
        "{UNARY_FN}\
         @group(0) @binding(1) var<storage, read> PART: array<{pt}>;\n\
         @group(0) @binding(2) var<storage, read> BIAS: array<T>;\n\
         @group(0) @binding(3) var<storage, read_write> Y: array<{yt}>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let slab = pu(1u); var v = PART[i];\n"
    );
    for k in 1..splits {
        let _ = writeln!(s, "  v += PART[i + {k}u * slab];");
    }
    let _ = writeln!(
        s,
        "  if (HAS_BIAS) {{ v += {pt}(f32(BIAS[((i * {wide}u) / pu(2u)) % pu(3u)])); }}\n  {out}\n}}"
    );
    s
}

pub(super) fn finish_fits(spec: &Spec) -> bool {
    (1..=MAX_SPLITS).contains(&(spec.get_u32("S", 2) as usize))
}

pub(super) static SPLIT_FINISH: KernelDef = KernelDef {
    name: "conv_split_finish",
    storage: &[Access::Read, Access::Read, Access::ReadWrite],
    source: Source::Generated(gen_split_finish),
};

/// Output parameters for [`finish`] / [`dispatch_or_finish`].
pub(crate) struct Finish {
    pub splits: usize,
    pub out_elems: usize,
    pub plane: usize,
    pub channels: usize,
    pub act: UnaryOp,
    pub out: DType,
}

/// Sums `f.splits` f32 slabs of `part` into `y` with optional `bias` and activation.
pub(crate) fn finish(
    ctx: &GpuContext,
    f: &Finish,
    part: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
) -> Result<()> {
    let vec = f.plane.is_multiple_of(4);
    let units = if vec { f.out_elems / 4 } else { f.out_elems };
    let spec = Spec::new()
        .u32("S", f.splits as u32)
        .bool("VEC", vec)
        .bool("HAS_BIAS", bias.is_some())
        .u32("ACT", f.act.code())
        .f16(f.out == DType::F16);
    let kernel = ctx.kernel(&SPLIT_FINISH, spec)?;
    let p = Params::new().uz(units)?.uz(units)?.uz(f.plane)?.uz(f.channels)?.f(f.act.alpha());
    ctx.dispatch(&kernel, &[part, bias.unwrap_or(ctx.dummy()), y], &p, ctx.grid_1d(units as u64, 256)?)
}

/// Dispatches `kernel` directly into `y` when `f.splits == 1`, or into an f32 partial buffer followed by
/// [`finish`] when `f.splits > 1`. `extra` binds an optional 5th buffer (e.g. `sites`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_or_finish(
    ctx: &GpuContext,
    kernel: &Kernel,
    (a, b, bias, y, extra): (
        &wgpu::Buffer,
        &wgpu::Buffer,
        Option<&wgpu::Buffer>,
        &wgpu::Buffer,
        Option<&wgpu::Buffer>,
    ),
    p: Params,
    groups: [u32; 3],
    chunk: usize,
    f: &Finish,
) -> Result<()> {
    let run = |bias_buf, out_buf, params: &Params| match extra {
        Some(ex) => ctx.dispatch(kernel, &[a, b, bias_buf, out_buf, ex], params, groups),
        None => ctx.dispatch(kernel, &[a, b, bias_buf, out_buf], params, groups),
    };
    if f.splits == 1 {
        return run(bias.unwrap_or(ctx.dummy()), y, &p);
    }
    let part = ctx.alloc(DType::F32.bytes(prod(&[f.splits, f.out_elems])?))?;
    let p = p.uz(f.splits)?.uz(chunk)?.uz(f.out_elems)?;
    run(ctx.dummy(), part.raw(), &p)?;
    finish(ctx, f, part.raw(), bias, y)
}

/// Shared split-K implicit-GEMM conv driver (`CONV_MODE` 1 forward/sites or 2 input-grad) for both regular
/// GEMM and tensor-core dispatchers. Returns `Ok(false)` only if `build` declines (tensor-core fallback).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_conv_split(
    ctx: &GpuContext,
    d: &super::Conv2dDesc,
    (plan_g, g): (&crate::kernels::gemm::GemmDesc, &crate::kernels::gemm::GemmDesc),
    (oh, ow): (usize, usize),
    bufs: (&wgpu::Buffer, &wgpu::Buffer, Option<&wgpu::Buffer>, &wgpu::Buffer, Option<&wgpu::Buffer>),
    (bm, bn, bk): (u32, u32, u32),
    (conv_mode, want_splits, allow_split, max_z, out): (u32, Option<usize>, bool, usize, DType),
    build: impl FnOnce(&crate::kernels::gemm::GemmDesc, bool, bool) -> Result<Option<std::sync::Arc<Kernel>>>,
) -> Result<bool> {
    use crate::kernels::gemm::{GemmBias, gemm_params, grid_mn};
    let (batch, channels) = (d.n * d.groups, if conv_mode == 1 { d.c_out } else { d.c_in });
    let tiles = plan_g.n.div_ceil(bn as usize) * plan_g.m.div_ceil(bm as usize);
    let (splits, chunk) = if allow_split {
        plan(bk as usize, g.k, tiles, batch, prod(&[d.n, channels, plan_g.n])?, want_splits)
    } else {
        (1, g.k)
    };
    let mut g = g.clone();
    if splits > 1 {
        (g.bias, g.act) = (GemmBias::None, UnaryOp::Identity);
    }
    let Some(kernel) = build(&g, splits > 1, bufs.4.is_some())? else { return Ok(false) };
    let p = gemm_params(&g)?.at(24).uz(d.h)?.uz(d.w)?.uz(oh)?.uz(ow)?;
    let groups = grid_mn(g.m, g.n, bm, bn, batch * splits, max_z)?;
    let f = Finish {
        splits,
        out_elems: d.n * channels * g.n,
        plane: g.n,
        channels,
        act: if conv_mode == 1 { d.act } else { UnaryOp::Identity },
        out,
    };
    dispatch_or_finish(ctx, &kernel, bufs, p, groups, chunk, &f)?;
    Ok(true)
}

/// Dispatches a regular-GEMM implicit conv (`CONV_MODE` 1 forward/sites or 2 input-grad) with optional split-K.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_gemm_conv(
    ctx: &GpuContext,
    d: &super::Conv2dDesc,
    descs: (&crate::kernels::gemm::GemmDesc, &crate::kernels::gemm::GemmDesc),
    ohow: (usize, usize),
    bufs: (&wgpu::Buffer, &wgpu::Buffer, Option<&wgpu::Buffer>, &wgpu::Buffer, Option<&wgpu::Buffer>),
    (conv_mode, cfg, want_splits, allow_split): (
        u32,
        Option<crate::kernels::gemm::TileConfig>,
        Option<usize>,
        bool,
    ),
) -> Result<()> {
    use crate::kernels::gemm::{self, GEMM, GEMM_SITES, base_spec, matmul_spec};
    let cfg = cfg.unwrap_or_else(|| gemm::pick_config_conv(ctx, descs.0));
    gemm::check_config(ctx, cfg)?;
    let tile = (cfg.bm, cfg.bn, cfg.bk);
    run_conv_split(
        ctx,
        d,
        descs,
        ohow,
        bufs,
        tile,
        (conv_mode, want_splits, allow_split, u32::MAX as usize, d.dtype),
        |g, split, sites| {
            let mut spec = matmul_spec(
                base_spec(g, cfg),
                g,
                tile,
                (g.k.is_multiple_of(4), false, g.n.is_multiple_of(4)),
                conv_mode,
            )
            .bool("SPLIT", split)
            .bool("OUT_F32", split && d.dtype == DType::F16);
            let def = if sites {
                spec = spec.bool("SITES", true);
                &GEMM_SITES
            } else {
                &GEMM
            };
            Ok(Some(ctx.kernel(def, super::conv_spec(spec, d))?))
        },
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::gemm::TileConfig;

    #[test]
    fn plan_covers_k_with_non_empty_chunks() {
        for cfg in [TileConfig::LARGE, TileConfig::MEDIUM, TileConfig::ROWS16] {
            for k in [1, 7, 27, 45, 288, 576, 1152, 4608] {
                for want in [None, Some(1), Some(2), Some(3), Some(8), Some(100)] {
                    let (s, chunk) = plan(cfg.bk as usize, k, 4, 16, 16 * 64 * 400, want);
                    assert!((1..=MAX_SPLITS).contains(&s), "{cfg:?} k {k} {want:?}: {s} chunks");
                    if s == 1 {
                        assert_eq!(chunk, k);
                    } else {
                        assert!(chunk.is_multiple_of(cfg.bk as usize));
                        assert!(
                            (s - 1) * chunk < k && s * chunk >= k,
                            "{cfg:?} k {k} {want:?}: {s} x {chunk}"
                        );
                    }
                }
            }
        }
        assert_eq!(plan(16, 576, 4, 16, 16 * 64 * 400, None).0, 4);
        assert_eq!(plan(8, 2304, 16, 16, 16 * 512 * 400, None).0, 2);
        assert_eq!(plan(16, 576, 50, 16, 16 * 64 * 6400, None).0, 1);
        assert_eq!(plan(16, 4608, 1, 30000, 30000 * 64, Some(8)).0, 2);
        // Tiny outputs (e.g. 64x64 P4/P5) skip automatic split-K, while explicit `want` still overrides.
        assert_eq!(plan(32, 2304, 8, 1, 256 * 16, None).0, 1);
        assert_eq!(plan(32, 2304, 8, 1, 256 * 16, Some(4)).0, 4);
        assert_eq!(plan(32, 576, 2, 2, 8_000, None).0, 2);
    }
}
