//! The tensor-core GEMM: validation, specialisation and dispatch.

use std::sync::Arc;

use super::shader::{COOP, COOP_CAT, COOP_RES};
use super::{CoopConfig, col_major_tiles, pick_config, pick_config_conv_batched, resolve_for, tune_bk};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::{
    GemmDesc, bias_code, gemm_params, grid_mn, matmul_spec, validate_gemm_buffers, vec_flags,
};
use crate::pipeline::{Kernel, KernelDef, Params, Spec};

pub(super) fn base_spec(d: &GemmDesc, out: DType, cfg: CoopConfig) -> Spec {
    Spec::new()
        .u32("BM", cfg.bm)
        .u32("BN", cfg.bn)
        .u32("BK", cfg.bk)
        .u32("WGM", cfg.wgm)
        .u32("WGN", cfg.wgn)
        .u32("ACT", d.act.code())
        .u32("BIAS_KIND", bias_code(d.bias))
        .bool("OUT_F16", out == DType::F16)
        .bool("DOUBLE_BUF", d.k > cfg.bk as usize)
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
    let Some(cfg) = resolve_for(ctx, cfg, d.k, || tune_bk(pick_config(d.m, d.n, batch), d.k))? else {
        return Ok(false);
    };
    if auto_cfg {
        let (splits, chunk) = crate::kernels::gemm::split::plan(d, (cfg.bm, cfg.bn, cfg.bk), true);
        if splits > 1 {
            let double_buf = d.k > cfg.bk as usize;
            let (a_col, b_col) = col_major_tiles(ctx, cfg, d.trans_a, d.trans_b, double_buf);
            return crate::kernels::gemm::split::run_gemm_split(
                ctx,
                d,
                out,
                (cfg.bm, cfg.bn, cfg.bk),
                (splits, chunk),
                (a, b, bias, res, c),
                |pg| {
                    let spec = matmul_spec(
                        base_spec(pg, DType::F32, cfg),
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
    }
    let double_buf = d.k > cfg.bk as usize;
    let (a_col, b_col) = col_major_tiles(ctx, cfg, d.trans_a, d.trans_b, double_buf);
    let mut spec = matmul_spec(base_spec(d, out, cfg), d, (cfg.bm, cfg.bn, cfg.bk), vec_flags(d), 0)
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
) -> Result<bool> {
    let Some(cfg) =
        resolve_for(ctx, None, d.k, || tune_bk(pick_config_conv_batched(d.m, d.n, d.batch.0), d.k))?
    else {
        return Ok(false);
    };
    let (va, _, vc) = vec_flags(d);
    let spec = matmul_spec(base_spec(d, DType::F16, cfg), d, (cfg.bm, cfg.bn, cfg.bk), (va, vec_b, vc), 0)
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
