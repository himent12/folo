//! The tensor-core GEMM: validation, specialisation and dispatch.

use std::sync::Arc;

use super::shader::{COOP, COOP_CAT, COOP_RES};
use super::{
    CoopConfig, col_major_tiles, conv_config_batched, double_buffered, pick_config, resolve_for, tune_bk,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::{
    GemmDesc, bias_code, gemm_params, grid_mn, matmul_spec, split, validate_gemm_buffers, vec_flags,
};
use crate::pipeline::{Kernel, KernelDef, Params, Spec};

pub(super) fn base_spec(d: &GemmDesc, out: DType, cfg: CoopConfig, double_buf: bool) -> Spec {
    Spec::new()
        .u32("BM", cfg.bm)
        .u32("BN", cfg.bn)
        .u32("BK", cfg.bk)
        .u32("WGM", cfg.wgm)
        .u32("WGN", cfg.wgn)
        .u32("ACT", d.act.code())
        .u32("BIAS_KIND", bias_code(d.bias))
        .bool("OUT_F16", out == DType::F16)
        .bool("DOUBLE_BUF", double_buf)
        .f16(true)
        .coop(true)
}

pub(super) fn build(ctx: &GpuContext, spec: Spec) -> Option<Arc<Kernel>> {
    build_def(ctx, &COOP, spec)
}

pub(super) fn build_def(ctx: &GpuContext, def: &'static KernelDef, spec: Spec) -> Option<Arc<Kernel>> {
    match ctx.kernel(def, spec) {
        Ok(k) => Some(k),
        Err(e) => {
            ctx.disable_tensor_cores(format!("a tensor-core kernel failed to build ({e})"));
            None
        }
    }
}

pub(super) fn check_io(ctx: &GpuContext, input: DType) -> Result<()> {
    if !ctx.caps().coop_f16 {
        return Err(GpuError::Unsupported("tensor cores (cooperative matrices; see FOLO_GPU_TENSOR_CORES)"));
    }
    if input != DType::F16 {
        return Err(GpuError::DType { op: "tensor-core gemm input", dtype: input });
    }
    Ok(())
}

/// Tensor-core GEMM (`A`, `B` f16; `C`, bias `out`). Ignores `GpuContext::set_tensor_cores`.
#[allow(clippy::too_many_arguments)]
pub fn gemm(
    ctx: &GpuContext,
    d: &GemmDesc,
    out: DType,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    c: &wgpu::Buffer,
    cfg: Option<CoopConfig>,
) -> Result<()> {
    check_io(ctx, d.dtype)?;
    let Some(bias_buf) = validate_gemm_buffers(ctx, d, DType::F16, out, a, b, bias, c)? else {
        return Ok(());
    };
    if !encode_gemm(ctx, d, out, a, b, bias_buf, c, cfg)? {
        return Err(GpuError::Unsupported("tensor cores (a tensor-core kernel failed to build)"));
    }
    Ok(())
}

/// Depth from which split-K's reduction costs less than what 64×64 tiles save over 32×32 ones.
const MIN_BIG_SPLIT_K: usize = 1536;

/// [`pick_config`], but keeps 64×64 tiles for a small, deep output when split-K fills the GPU with them.
fn pick_gemm(d: &GemmDesc, batch: usize) -> CoopConfig {
    let (cfg, big) = (tune_bk(pick_config(d.m, d.n, batch), d.k), CoopConfig::C64X64);
    let (splits, _) = split::plan(d, (big.bm, big.bn, big.bk), true);
    let groups = big.groups(d.m, d.n, batch.saturating_mul(splits));
    let deep = d.m > 32 && d.n > 32 && d.k >= MIN_BIG_SPLIT_K;
    if deep && cfg == CoopConfig::C32X32 && splits > 1 && groups >= 128 { big } else { cfg }
}

/// Encodes a validated GEMM on tensor cores. Returns `false` if build fails.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gemm(
    ctx: &GpuContext,
    d: &GemmDesc,
    out: DType,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    bias: &wgpu::Buffer,
    c: &wgpu::Buffer,
    cfg: Option<CoopConfig>,
) -> Result<bool> {
    encode_gemm_res(ctx, d, out, a, b, bias, None, c, cfg)
}

/// Encodes a validated GEMM on tensor cores (with optional dense residual `res`). Returns `false` if build fails.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gemm_res(
    ctx: &GpuContext,
    d: &GemmDesc,
    out: DType,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    bias: &wgpu::Buffer,
    res: Option<&wgpu::Buffer>,
    c: &wgpu::Buffer,
    cfg: Option<CoopConfig>,
) -> Result<bool> {
    if res.is_some() && ctx.caps().max_storage_buffers < 5 {
        return Ok(false);
    }
    let auto_cfg = cfg.is_none();
    let batch = d.batch.0.saturating_mul(d.batch.1);
    let plan = |c: CoopConfig| {
        let (splits, chunk) = if auto_cfg { split::plan(d, (c.bm, c.bn, c.bk), true) } else { (1, d.k) };
        let groups = c.groups(d.m, d.n, batch.saturating_mul(splits));
        Ok((double_buffered(c, chunk, groups), (splits, chunk)))
    };
    let Some((cfg, double_buf, (splits, chunk))) = resolve_for(ctx, cfg, || pick_gemm(d, batch), plan)?
    else {
        return Ok(false);
    };
    let (a_col, b_col) = col_major_tiles(ctx, cfg, d.trans_a, d.trans_b, double_buf);
    if splits > 1 {
        return split::run_gemm_split(
            ctx,
            d,
            out,
            (cfg.bm, cfg.bn, cfg.bk),
            (splits, chunk),
            (a, b, bias, res, c),
            |pg| {
                let spec = matmul_spec(
                    base_spec(pg, DType::F32, cfg, double_buf),
                    pg,
                    (cfg.bm, cfg.bn, cfg.bk),
                    vec_flags(pg),
                    0,
                )
                .bool("A_COL", a_col)
                .bool("B_COL", b_col)
                .bool("SPLIT", true);
                Ok(build_def(ctx, &COOP, spec))
            },
        );
    }
    let mut spec =
        matmul_spec(base_spec(d, out, cfg, double_buf), d, (cfg.bm, cfg.bn, cfg.bk), vec_flags(d), 0)
            .bool("A_COL", a_col)
            .bool("B_COL", b_col);
    let def = if res.is_some() {
        spec = spec.bool("HAS_RESIDUAL", true);
        &COOP_RES
    } else {
        &COOP
    };
    let Some(k) = build_def(ctx, def, spec) else { return Ok(false) };
    let bufs_5 = [a, b, bias, c, res.unwrap_or(ctx.dummy())];
    let bufs = if res.is_some() { &bufs_5[..] } else { &bufs_5[..4] };
    ctx.dispatch(&k, bufs, &gemm_params(d)?, grid_mn(d.m, d.n, cfg.bm, cfg.bn, batch, u32::MAX as usize)?)?;
    Ok(true)
}

/// [`encode_gemm`] with `B` read in place from row blocks in separate buffers (`crate::kernels::gemm_cat`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gemm_cat(
    ctx: &GpuContext,
    d: &GemmDesc,
    a: &wgpu::Buffer,
    b0: &wgpu::Buffer,
    bias: &wgpu::Buffer,
    c: &wgpu::Buffer,
    rest: &[&wgpu::Buffer],
    p: &Params,
    parts: u32,
    vec_b: bool,
    experimental_short: bool,
) -> Result<bool> {
    let exp_short = experimental_short
        && ctx.experimental_short_conv_tiles()
        && !folo_core::is_grad_enabled()
        && d.batch == (1, 1);
    let Some(cfg) = conv_config_batched(ctx, d.m, d.n, d.k, d.batch.0, exp_short) else { return Ok(false) };
    let (va, _, vc) = vec_flags(d);
    let double_buf = double_buffered(cfg, d.k, cfg.groups(d.m, d.n, d.batch.0));
    let spec = matmul_spec(
        base_spec(d, DType::F16, cfg, double_buf),
        d,
        (cfg.bm, cfg.bn, cfg.bk),
        (va, vec_b, vc),
        0,
    )
    .u32("CAT", parts);
    let Some(k) = build_def(ctx, &COOP_CAT, spec) else { return Ok(false) };
    debug_assert!(rest.len() <= 3);
    let mut all = [ctx.dummy(); 7];
    all[..4].copy_from_slice(&[a, b0, bias, c]);
    all[4..4 + rest.len()].copy_from_slice(rest);
    ctx.dispatch(
        &k,
        &all[..4 + rest.len()],
        p,
        grid_mn(d.m, d.n, cfg.bm, cfg.bn, d.batch.0, u32::MAX as usize)?,
    )?;
    Ok(true)
}
