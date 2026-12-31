//! Tiled GEMM (`C = alpha · op(A) · op(B) (+ bias) → act`), thin-`M` warp-per-column GEMM (`thin`), plain-GEMM
//! Split-K (`split`), batched/transposed variants, f16 storage, concatenated `B` (`gemm_cat`), and implicit-GEMM
//! convolutions (`conv`).

mod config;
pub(crate) mod shader;
pub(crate) mod split;
pub(crate) mod thin;

pub use config::{BatchStrides, GemmBias, GemmDesc, TileConfig, pick_config, pick_config_conv};
pub(crate) use config::{check_config, covers, phase_dx_config, pointwise_config, pointwise_dx_config};
pub(crate) use shader::gen_gemm;
pub(crate) use split::split_finish_fits;
pub(crate) use thin::thin_fits;

use super::check_buf;
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::coop;
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};
pub(crate) static GEMM: KernelDef = KernelDef::generated("gemm", &[R, R, R, RW], gen_gemm);
pub(crate) static GEMM_CAT: KernelDef = KernelDef::generated("gemm_cat", &[R, R, R, RW, R, R, R], gen_gemm);
pub(crate) static GEMM_SITES: KernelDef = KernelDef::generated("gemm_sites", &[R, R, R, RW, R], gen_gemm);
pub(crate) static GEMM_RES: KernelDef = KernelDef::generated("gemm_res", &[R, R, R, RW, R], gen_gemm);

/// Highest element index (exclusive) a strided batched matrix operand touches (0 when empty).
pub(crate) fn extent(
    s: &BatchStrides,
    batch: (usize, usize),
    rows: usize,
    cols: usize,
    ld: usize,
) -> Result<usize> {
    if rows == 0 || cols == 0 || batch.0 == 0 || batch.1 == 0 {
        return Ok(0);
    }
    (|| {
        s.offset
            .checked_add((batch.0 - 1).checked_mul(s.outer)?)?
            .checked_add((batch.1 - 1).checked_mul(s.inner)?)?
            .checked_add((rows - 1).checked_mul(ld)?)?
            .checked_add(cols)
    })()
    .ok_or_else(|| GpuError::Limit(format!("gemm operand extent overflows ({s:?}, {rows}x{cols}, ld {ld})")))
}

pub(crate) fn bias_code(b: GemmBias) -> u32 {
    match b {
        GemmBias::None => 0,
        GemmBias::Row => 1,
        GemmBias::Col => 2,
    }
}

pub(crate) fn base_spec(d: &GemmDesc, cfg: TileConfig) -> Spec {
    Spec::new()
        .u32("BM", cfg.bm)
        .u32("BN", cfg.bn)
        .u32("BK", cfg.bk)
        .u32("TM", cfg.tm)
        .u32("TN", cfg.tn)
        .u32("ACT", d.act.code())
        .u32("BIAS_KIND", bias_code(d.bias))
        .f16(d.dtype == DType::F16)
}

/// Appends `VEC_{A,B,C}`, `TRANS_{A,B}`, `CHECK_{M,N,K}`, and `CONV_MODE` to `spec` (shared by regular GEMM,
/// implicit-GEMM conv, and tensor-core dispatchers).
pub(crate) fn matmul_spec(
    spec: Spec,
    d: &GemmDesc,
    (bm, bn, bk): (u32, u32, u32),
    (va, vb, vc): (bool, bool, bool),
    conv_mode: u32,
) -> Spec {
    spec.bool("VEC_A", va)
        .bool("VEC_B", vb)
        .bool("VEC_C", vc)
        .bool("TRANS_A", d.trans_a)
        .bool("TRANS_B", d.trans_b)
        .bool("CHECK_M", !d.m.is_multiple_of(bm as usize))
        .bool("CHECK_N", !d.n.is_multiple_of(bn as usize))
        .bool("CHECK_K", !d.k.is_multiple_of(bk as usize) || d.k == 0)
        .u32("CONV_MODE", conv_mode)
}

/// `(vec_a, vec_b, vec_c)` 4-element vector-load eligibility for plain GEMM `d`.
pub(crate) fn vec_flags(d: &GemmDesc) -> (bool, bool, bool) {
    let va = d.lda.is_multiple_of(4) && d.a.aligned4() && if d.trans_a { d.m } else { d.k }.is_multiple_of(4);
    let vb = d.ldb.is_multiple_of(4) && d.b.aligned4() && if d.trans_b { d.k } else { d.n }.is_multiple_of(4);
    let vc = d.ldc.is_multiple_of(4) && d.c.aligned4() && d.n.is_multiple_of(4);
    (va, vb, vc)
}

/// Workgroup grid `[ceil(n/bn), ceil(m/bm), layers]` with `u32` (and optional `max_z`) checks.
pub(crate) fn grid_mn(m: usize, n: usize, bm: u32, bn: u32, layers: usize, max_z: usize) -> Result<[u32; 3]> {
    Ok([
        u32::try_from(n.div_ceil(bn as usize)).map_err(|_| GpuError::Limit("gemm N too large".into()))?,
        u32::try_from(m.div_ceil(bm as usize)).map_err(|_| GpuError::Limit("gemm M too large".into()))?,
        u32::try_from(layers)
            .ok()
            .filter(|&z| (z as usize) <= max_z)
            .ok_or_else(|| GpuError::Limit("gemm batch too large".into()))?,
    ])
}

pub(crate) fn gemm_params(d: &GemmDesc) -> Result<Params> {
    let mut p = Params::new();
    for v in [d.m, d.n, d.k, d.lda, d.ldb, d.ldc, d.batch.1] {
        p = p.uz(v)?;
    }
    p = p.f(d.alpha);
    for s in [d.a, d.b, d.c] {
        p = p.uz(s.offset)?.uz(s.outer)?.uz(s.inner)?;
    }
    p.f(d.act.alpha()).uz(d.bias_strides.offset)?.uz(d.bias_strides.outer)?.uz(d.bias_strides.inner)
}

pub(crate) fn check_dtype(ctx: &GpuContext, dtype: DType, _op: &'static str) -> Result<()> {
    if dtype == DType::F16 && !ctx.caps().shader_f16 {
        return Err(GpuError::Unsupported("shader-f16"));
    }
    Ok(())
}

/// Validates leading dimensions, batch, and A/B/C/bias buffer extents; returns `Ok(None)` when output is empty.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_gemm_buffers<'a>(
    ctx: &'a GpuContext,
    d: &GemmDesc,
    ab_dt: DType,
    out_dt: DType,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    bias: Option<&'a wgpu::Buffer>,
    c: &wgpu::Buffer,
) -> Result<Option<&'a wgpu::Buffer>> {
    let (ar, ac) = if d.trans_a { (d.k, d.m) } else { (d.m, d.k) };
    let (br, bc) = if d.trans_b { (d.n, d.k) } else { (d.k, d.n) };
    shape_error_if!(
        d.lda < ac || d.ldb < bc || d.ldc < d.n,
        format!("gemm: leading dimensions too small in {d:?}")
    );
    shape_error_if!(d.batch.1 == 0, "gemm: inner batch count must be non-zero");
    if d.m == 0 || d.n == 0 || d.batch.0 == 0 {
        return Ok(None);
    }
    check_buf(a, extent(&d.a, d.batch, ar, ac, d.lda)?, ab_dt, "gemm A")?;
    check_buf(b, extent(&d.b, d.batch, br, bc, d.ldb)?, ab_dt, "gemm B")?;
    check_buf(c, extent(&d.c, d.batch, d.m, d.n, d.ldc)?, out_dt, "gemm C")?;
    let bias_len = match d.bias {
        GemmBias::None => 0,
        GemmBias::Row => d.m,
        GemmBias::Col => d.n,
    };
    let bias_buf = match (d.bias, bias) {
        (GemmBias::None, _) => ctx.dummy(),
        (_, Some(bb)) => {
            check_buf(bb, extent(&d.bias_strides, d.batch, 1, bias_len, bias_len)?, out_dt, "gemm bias")?;
            bb
        }
        (_, None) => return Err(shape_err("gemm: bias kind set but no bias buffer")),
    };
    Ok(Some(bias_buf))
}

/// Encodes a GEMM described by `d`. `bias` is required when `d.bias != GemmBias::None`.
pub fn gemm(
    ctx: &GpuContext,
    d: &GemmDesc,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    c: &wgpu::Buffer,
) -> Result<()> {
    gemm_impl(ctx, d, a, b, bias, None, c, None)
}

/// [`gemm`] with an explicit tile configuration (benchmarks and tuning).
pub fn gemm_with_config(
    ctx: &GpuContext,
    d: &GemmDesc,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    c: &wgpu::Buffer,
    cfg: TileConfig,
) -> Result<()> {
    gemm_impl(ctx, d, a, b, bias, None, c, Some(cfg))
}

/// [`gemm_with_config`] adding a dense residual `res` (same layout and dtype as `C`) in F32 registers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_with_config_res(
    ctx: &GpuContext,
    d: &GemmDesc,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    res: &wgpu::Buffer,
    c: &wgpu::Buffer,
    cfg: TileConfig,
) -> Result<()> {
    gemm_impl(ctx, d, a, b, bias, Some(res), c, Some(cfg))
}

#[allow(clippy::too_many_arguments)]
fn gemm_impl(
    ctx: &GpuContext,
    d: &GemmDesc,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    res: Option<&wgpu::Buffer>,
    c: &wgpu::Buffer,
    cfg: Option<TileConfig>,
) -> Result<()> {
    check_dtype(ctx, d.dtype, if res.is_some() { "gemm_res" } else { "gemm" })?;
    if res.is_some() && ctx.caps().max_storage_buffers < 5 {
        return Err(GpuError::Unsupported("gemm_res: 5 storage buffers per shader stage"));
    }
    if let Some(cfg) = cfg {
        check_config(ctx, cfg)?;
    }
    let Some(bias_buf) = validate_gemm_buffers(ctx, d, d.dtype, d.dtype, a, b, bias, c)? else {
        return Ok(());
    };
    if let Some(r) = res {
        check_buf(r, extent(&d.c, d.batch, d.m, d.n, d.ldc)?, d.dtype, "gemm residual")?;
    } else if cfg.is_none() && d.k > 0 {
        let will_coop = d.dtype == DType::F16 && ctx.tensor_cores();
        if thin::try_encode_thin(ctx, d, d.dtype, a, b, bias_buf, c, will_coop)? {
            return Ok(());
        }
        if will_coop && coop::encode_gemm(ctx, d, DType::F16, a, b, bias_buf, c, None)? {
            return Ok(());
        }
    }
    let auto_cfg = cfg.is_none();
    let cfg = match cfg {
        Some(cfg) => cfg,
        None => {
            let cfg = pick_config(ctx, d);
            check_config(ctx, cfg)?;
            cfg
        }
    };
    if auto_cfg {
        let (splits, chunk) = split::plan(d, (cfg.bm, cfg.bn, cfg.bk), false);
        if splits > 1 {
            split::run_gemm_split(
                ctx,
                d,
                d.dtype,
                (cfg.bm, cfg.bn, cfg.bk),
                (splits, chunk),
                (a, b, bias_buf, res, c),
                |pg| {
                    let spec =
                        matmul_spec(base_spec(pg, cfg), pg, (cfg.bm, cfg.bn, cfg.bk), vec_flags(pg), 0)
                            .bool("SPLIT", true)
                            .bool("OUT_F32", d.dtype == DType::F16);
                    Ok(Some(ctx.kernel(&GEMM, spec)?))
                },
            )?;
            return Ok(());
        }
    }
    let mut spec = matmul_spec(base_spec(d, cfg), d, (cfg.bm, cfg.bn, cfg.bk), vec_flags(d), 0);
    let def = if res.is_some() {
        spec = spec.bool("HAS_RESIDUAL", true);
        &GEMM_RES
    } else {
        &GEMM
    };
    let k = ctx.kernel(def, spec)?;
    let batch =
        d.batch.0.checked_mul(d.batch.1).ok_or_else(|| GpuError::Limit("gemm batch too large".into()))?;
    let bufs_5 = [a, b, bias_buf, c, res.unwrap_or(ctx.dummy())];
    let bufs = if res.is_some() { &bufs_5[..] } else { &bufs_5[..4] };
    ctx.dispatch(&k, bufs, &gemm_params(d)?, grid_mn(d.m, d.n, cfg.bm, cfg.bn, batch, u32::MAX as usize)?)
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[
    &GEMM,
    &GEMM_CAT,
    &GEMM_SITES,
    &GEMM_RES,
    &thin::GEMM_THIN,
    &split::GEMM_SPLIT_FINISH,
    &split::GEMM_SPLIT_FINISH_RES,
];
