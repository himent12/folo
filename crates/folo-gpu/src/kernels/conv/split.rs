//! Split-K for implicit-GEMM convs: splits long-`K` layers with few output tiles into chunks writing f32 partial
//! slabs, then [`SPLIT_FINISH`] / [`SPLIT_FINISH_RES`] / [`UP2X_SPLIT_FINISH`] sums the slabs and applies bias,
//! optional residual, and activation.

use std::fmt::Write as _;

use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm_cat::CAT_WORD;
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

/// Optional extra inputs / output mode carried through [`run_conv_split`].
#[derive(Clone, Copy)]
pub(crate) enum ConvExtra<'a> {
    None,
    Sites(&'a wgpu::Buffer),
    Residual(&'a wgpu::Buffer),
    Cat { rest: [&'a wgpu::Buffer; 3], parts: u32, table: [u32; 12] },
    Up2x { h: usize, w: usize },
}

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
    let (splits, vec, has_res) = (spec.get_u32("S", 2), spec.get_bool("VEC"), spec.get_bool("HAS_RESIDUAL"));
    let (pt, yt, wide, out) = if vec {
        ("vec4<f32>", "vec4<T>", 4, "Y[i] = vec4<T>(unary4(ACT, v, pf(4u)));")
    } else {
        ("f32", "T", 1, "Y[i] = T(unary1(ACT, v, pf(4u)));")
    };
    let res_bind = if has_res {
        format!("@group(0) @binding(4) var<storage, read> RES: array<{yt}>;\n")
    } else {
        String::new()
    };
    let res_add = if has_res { format!("  v += {pt}(RES[i]);\n") } else { String::new() };
    let mut s = format!(
        "{UNARY_FN}\
         @group(0) @binding(1) var<storage, read> PART: array<{pt}>;\n\
         @group(0) @binding(2) var<storage, read> BIAS: array<T>;\n\
         @group(0) @binding(3) var<storage, read_write> Y: array<{yt}>;\n\
         {res_bind}\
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
        "  if (HAS_BIAS) {{ v += {pt}(f32(BIAS[((i * {wide}u) / pu(2u)) % pu(3u)])); }}\n{res_add}  {out}\n}}"
    );
    s
}

fn gen_up2x_split_finish(spec: &Spec) -> String {
    let splits = spec.get_u32("S", 2);
    let mut s = String::from(
        "@group(0) @binding(1) var<storage, read> PART: array<f32>;\n\
         @group(0) @binding(2) var<storage, read> BIAS: array<T>;\n\
         @group(0) @binding(3) var<storage, read_write> Y: array<T>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_index) lid: u32) {\n\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) { return; }\n\
         \x20 let slab = pu(0u); let h = pu(1u); let w = pu(2u); let cout = pu(3u);\n\
         \x20 let w2 = w * 2u; let h2 = h * 2u; let hw = h * w;\n\
         \x20 let ox = i % w2; var t = i / w2; let oy = t % h2; t = t / h2;\n\
         \x20 let co = t % cout; let b = t / cout;\n\
         \x20 let q = ((oy & 1u) << 1u) | (ox & 1u);\n\
         \x20 let base = ((b * 4u + q) * cout + co) * hw + (oy >> 1u) * w + (ox >> 1u);\n\
         \x20 var v = PART[base];\n",
    );
    for k in 1..splits {
        let _ = writeln!(s, "  v += PART[base + {k}u * slab];");
    }
    s.push_str("  if (HAS_BIAS) { v += f32(BIAS[co]); }\n  Y[i] = T(v);\n}\n");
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

pub(super) static SPLIT_FINISH_RES: KernelDef = KernelDef {
    name: "conv_split_finish_res",
    storage: &[Access::Read, Access::Read, Access::ReadWrite, Access::Read],
    source: Source::Generated(gen_split_finish),
};

pub(super) static UP2X_SPLIT_FINISH: KernelDef = KernelDef {
    name: "conv_up2x_split_finish",
    storage: &[Access::Read, Access::Read, Access::ReadWrite],
    source: Source::Generated(gen_up2x_split_finish),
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

/// Sums `f.splits` f32 slabs of `part` into `y` with optional `bias`, optional `res`, and activation.
pub(crate) fn finish(
    ctx: &GpuContext,
    f: &Finish,
    part: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    res: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
) -> Result<()> {
    let vec = f.plane.is_multiple_of(4);
    let units = if vec { f.out_elems / 4 } else { f.out_elems };
    let mut spec = Spec::new()
        .u32("S", f.splits as u32)
        .bool("VEC", vec)
        .bool("HAS_BIAS", bias.is_some())
        .u32("ACT", f.act.code())
        .f16(f.out == DType::F16);
    let p = Params::new().uz(units)?.uz(units)?.uz(f.plane)?.uz(f.channels)?.f(f.act.alpha());
    let grid = ctx.grid_1d(units as u64, 256)?;
    if let Some(res_buf) = res {
        spec = spec.bool("HAS_RESIDUAL", true);
        let kernel = ctx.kernel(&SPLIT_FINISH_RES, spec)?;
        ctx.dispatch(&kernel, &[part, bias.unwrap_or(ctx.dummy()), y, res_buf], &p, grid)
    } else {
        let kernel = ctx.kernel(&SPLIT_FINISH, spec)?;
        ctx.dispatch(&kernel, &[part, bias.unwrap_or(ctx.dummy()), y], &p, grid)
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_up2x(
    ctx: &GpuContext,
    splits: usize,
    out_elems: usize,
    h: usize,
    w: usize,
    channels: usize,
    out: DType,
    part: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
) -> Result<()> {
    let spec = Spec::new().u32("S", splits as u32).bool("HAS_BIAS", bias.is_some()).f16(out == DType::F16);
    let kernel = ctx.kernel(&UP2X_SPLIT_FINISH, spec)?;
    let p = Params::new().uz(out_elems)?.uz(h)?.uz(w)?.uz(channels)?;
    ctx.dispatch(&kernel, &[part, bias.unwrap_or(ctx.dummy()), y], &p, ctx.grid_1d(out_elems as u64, 256)?)
}

/// Dispatches `kernel` directly into `y` when `f.splits == 1`, or into an f32 partial buffer followed by
/// [`finish`] / [`finish_up2x`] when `f.splits > 1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_or_finish(
    ctx: &GpuContext,
    kernel: &Kernel,
    (a, b, bias, y, extra): (
        &wgpu::Buffer,
        &wgpu::Buffer,
        Option<&wgpu::Buffer>,
        &wgpu::Buffer,
        ConvExtra<'_>,
    ),
    p: Params,
    groups: [u32; 3],
    chunk: usize,
    f: &Finish,
) -> Result<()> {
    let with_cat = |mut params: Params| -> Params {
        if let ConvExtra::Cat { table, .. } = extra {
            params = params.at(CAT_WORD);
            for v in table {
                params = params.u(v);
            }
        }
        params
    };
    let run = |bias_buf, out_buf, params: &Params, is_split: bool| match extra {
        ConvExtra::None | ConvExtra::Up2x { .. } => {
            ctx.dispatch(kernel, &[a, b, bias_buf, out_buf], params, groups)
        }
        ConvExtra::Sites(ex) => ctx.dispatch(kernel, &[a, b, bias_buf, out_buf, ex], params, groups),
        ConvExtra::Residual(res) if !is_split => {
            ctx.dispatch(kernel, &[a, b, bias_buf, out_buf, res], params, groups)
        }
        ConvExtra::Residual(_) => ctx.dispatch(kernel, &[a, b, bias_buf, out_buf], params, groups),
        ConvExtra::Cat { rest, .. } => {
            ctx.dispatch(kernel, &[a, b, bias_buf, out_buf, rest[0], rest[1], rest[2]], params, groups)
        }
    };
    if f.splits == 1 {
        let p = with_cat(p);
        return run(bias.unwrap_or(ctx.dummy()), y, &p, false);
    }
    let part = ctx.alloc(DType::F32.bytes(prod(&[f.splits, f.out_elems])?))?;
    let p = with_cat(p.uz(f.splits)?.uz(chunk)?.uz(f.out_elems)?);
    run(ctx.dummy(), part.raw(), &p, true)?;
    match extra {
        ConvExtra::Up2x { h, w } => {
            finish_up2x(ctx, f.splits, f.out_elems, h, w, f.channels, f.out, part.raw(), bias, y)
        }
        ConvExtra::Residual(res) => finish(ctx, f, part.raw(), bias, Some(res), y),
        _ => finish(ctx, f, part.raw(), bias, None, y),
    }
}

/// Shared split-K implicit-GEMM conv driver (`CONV_MODE` 1 forward/sites/residual/cat/up2x or 2 input-grad)
/// for both regular GEMM and tensor-core dispatchers. Returns `Ok(false)` only if `build` declines.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_conv_split(
    ctx: &GpuContext,
    d: &super::Conv2dDesc,
    (plan_g, g): (&crate::kernels::gemm::GemmDesc, &crate::kernels::gemm::GemmDesc),
    (oh, ow): (usize, usize),
    (a, b, bias, y, extra): (
        &wgpu::Buffer,
        &wgpu::Buffer,
        Option<&wgpu::Buffer>,
        &wgpu::Buffer,
        ConvExtra<'_>,
    ),
    (bm, bn, bk): (u32, u32, u32),
    (conv_mode, want_splits, allow_split, max_z, out): (u32, Option<usize>, bool, usize, DType),
    build: impl FnOnce(
        &crate::kernels::gemm::GemmDesc,
        bool,
        ConvExtra<'_>,
    ) -> Result<Option<std::sync::Arc<Kernel>>>,
) -> Result<bool> {
    use crate::kernels::gemm::{BatchStrides, GemmBias, gemm_params, grid_mn};
    let is_up2x = matches!(extra, ConvExtra::Up2x { .. });
    let batch = if is_up2x {
        d.n.checked_mul(4).ok_or_else(|| GpuError::Limit("conv_up2x batch overflows".into()))?
    } else {
        d.n * d.groups
    };
    let channels = if conv_mode == 1 { d.c_out } else { d.c_in };
    let out_elems =
        if is_up2x { prod(&[d.n, 4, channels, plan_g.n])? } else { prod(&[d.n, channels, plan_g.n])? };
    let tiles = plan_g.n.div_ceil(bn as usize) * plan_g.m.div_ceil(bm as usize);
    let (splits, chunk) =
        if allow_split { plan(bk as usize, g.k, tiles, batch, out_elems, want_splits) } else { (1, g.k) };
    if splits == 1 && matches!(extra, ConvExtra::Residual(_)) && ctx.caps().max_storage_buffers < 5 {
        return Err(GpuError::Unsupported("conv2d_add: 5 storage buffers per shader stage"));
    }
    let mut g = g.clone();
    if splits > 1 {
        (g.bias, g.act) = (GemmBias::None, UnaryOp::Identity);
        if let ConvExtra::Up2x { h, w } = extra {
            let hw = h * w;
            g.ldc = hw;
            g.c = BatchStrides { offset: 0, outer: 4 * d.c_out * hw, inner: d.c_out * hw };
        }
    }
    let Some(kernel) = build(&g, splits > 1, extra)? else { return Ok(false) };
    let p = gemm_params(&g)?.at(24).uz(d.h)?.uz(d.w)?.uz(oh)?.uz(ow)?;
    let groups = grid_mn(g.m, g.n, bm, bn, batch * splits, max_z)?;
    let f = Finish {
        splits,
        out_elems: if is_up2x { prod(&[d.n, 4, channels, g.n])? } else { d.n * channels * g.n },
        plane: g.n,
        channels,
        act: if conv_mode == 1 { d.act } else { UnaryOp::Identity },
        out,
    };
    dispatch_or_finish(ctx, &kernel, (a, b, bias, y, extra), p, groups, chunk, &f)?;
    Ok(true)
}

/// Dispatches a regular-GEMM implicit conv (`CONV_MODE` 1 forward/sites/residual/cat/up2x or 2 input-grad)
/// with optional split-K.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_gemm_conv(
    ctx: &GpuContext,
    d: &super::Conv2dDesc,
    descs: (&crate::kernels::gemm::GemmDesc, &crate::kernels::gemm::GemmDesc),
    ohow: (usize, usize),
    bufs: (&wgpu::Buffer, &wgpu::Buffer, Option<&wgpu::Buffer>, &wgpu::Buffer, ConvExtra<'_>),
    (conv_mode, cfg, want_splits, allow_split): (
        u32,
        Option<crate::kernels::gemm::TileConfig>,
        Option<usize>,
        bool,
    ),
) -> Result<()> {
    use crate::kernels::gemm::{self, GEMM, GEMM_CAT, GEMM_RES, GEMM_SITES, base_spec, matmul_spec};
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
        |g, split, extra| {
            let vc =
                if matches!(extra, ConvExtra::Up2x { .. }) && !split { false } else { g.n.is_multiple_of(4) };
            let mut spec =
                matmul_spec(base_spec(g, cfg), g, tile, (g.k.is_multiple_of(4), false, vc), conv_mode)
                    .bool("SPLIT", split)
                    .bool("OUT_F32", split && d.dtype == DType::F16);
            let def = match extra {
                ConvExtra::Sites(_) => {
                    spec = spec.bool("SITES", true);
                    &GEMM_SITES
                }
                ConvExtra::Residual(_) if !split => {
                    spec = spec.bool("HAS_RESIDUAL", true);
                    &GEMM_RES
                }
                ConvExtra::Cat { parts, .. } => {
                    spec = spec.u32("CAT", parts);
                    &GEMM_CAT
                }
                ConvExtra::Up2x { .. } => {
                    spec = spec.bool("UP2X", true);
                    &GEMM
                }
                ConvExtra::None | ConvExtra::Residual(_) => &GEMM,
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
