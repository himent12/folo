//! FlashAttention backward pass orchestration and row-dot helper `D[b, h, q] = sum_d dO * O`.

use std::fmt::Write as _;

use super::{
    FlashAttnConfig, FlashAttnGradOut, TILED_MAX_HD, bwd_coop, bwd_scalar, scalar_x_prelude, validate_common,
    vec4_x_prelude,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::layer_norm::check_storage_buf;
use crate::kernels::{prod, strided, use_subgroups};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

use Access::{Read as R, ReadWrite as RW};

static FLASH_BWD_D: KernelDef =
    KernelDef { name: "flash_attn_bwd_d", storage: &[R, R, RW], source: Source::Generated(gen_bwd_d) };

pub(super) static BWD_D_DEF: &KernelDef = &FLASH_BWD_D;

fn clamp_t(spec: &Spec) -> u32 {
    match spec.get_u32("GRP", 16) {
        8 | 16 | 32 | 256 => spec.get_u32("GRP", 16),
        _ => 16,
    }
}

fn gen_bwd_d(spec: &Spec) -> String {
    let t = clamp_t(spec);
    let sg = spec.is_subgroups() && t <= 32;
    let x_f16 = spec.is_f16() && spec.get_bool("X_F16");
    let vec4 = spec.get_bool("VEC4");
    let out_bnhd = spec.get_bool("OUT_BNHD");
    let items_per_wg = 256 / t;

    let mut s = String::with_capacity(1536);
    if vec4 {
        s.push_str(vec4_x_prelude(x_f16));
    } else {
        s.push_str(&scalar_x_prelude(x_f16));
    }
    let elem_ty = if vec4 { "XV" } else { "XE" };
    let _ = writeln!(
        s,
        "@group(0) @binding(1) var<storage, read> O: array<{elem_ty}>;\n\
         @group(0) @binding(2) var<storage, read> DO: array<{elem_ty}>;\n\
         @group(0) @binding(3) var<storage, read_write> D: array<f32>;"
    );
    if !sg {
        let _ = writeln!(s, "var<workgroup> sh: array<f32, 256>;");
    }
    let o_off = if out_bnhd { "((bi * n_q + qi) * heads + hi) * stride" } else { "row * stride" };
    let acc_expr = if vec4 {
        "acc += dot(XVL(DO[base + j]), XVL(O[base + j]));"
    } else {
        "acc += XL(DO[base + j]) * XL(O[base + j]);"
    };
    let _ = writeln!(
        s,
        "@compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let total = pu(0u); let heads = pu(1u); let n_q = pu(2u); let stride = pu(3u);\n\
         \x20 let grp = lid / {t}u; let lg = lid - grp * {t}u;\n\
         \x20 let row = (wid.y * nwg.x + wid.x) * {items_per_wg}u + grp;\n\
         \x20 let valid = row < total;\n\
         \x20 let bh = select(0u, row / n_q, valid); let qi = select(0u, row - bh * n_q, valid);\n\
         \x20 let bi = bh / heads; let hi = bh - bi * heads;\n\
         \x20 let base = {o_off};\n\
         \x20 var acc = 0.0;\n\
         \x20 if (valid) {{\n\
         \x20   for (var j = lg; j < stride; j += {t}u) {{ {acc_expr} }}\n\
         \x20 }}"
    );
    if sg {
        let mut m = 1u32;
        while m < t {
            let _ = writeln!(s, "  acc += subgroupShuffleXor(acc, {m}u);");
            m <<= 1;
        }
        let _ = writeln!(s, "  if (valid && lg == 0u) {{ D[row] = acc; }}");
    } else {
        let _ = writeln!(
            s,
            "  sh[lid] = acc; workgroupBarrier();\n\
             \x20 for (var st = {}u; st > 0u; st >>= 1u) {{\n\
             \x20   if (lg < st) {{ sh[lid] += sh[lid + st]; }}\n\
             \x20   workgroupBarrier();\n\
             \x20 }}\n\
             \x20 if (valid && lg == 0u) {{ D[row] = sh[lid]; }}",
            t / 2
        );
    }
    let _ = writeln!(s, "}}");
    s
}

fn dispatch_bwd_d(
    ctx: &GpuContext,
    o: &wgpu::Buffer,
    grad_o: &wgpu::Buffer,
    d_buf: &wgpu::Buffer,
    cfg: FlashAttnConfig,
) -> Result<()> {
    let total = prod(&[cfg.b, cfg.heads, cfg.n_q])?;
    let vec4 = cfg.head_dim.is_multiple_of(4);
    let stride = if vec4 { cfg.head_dim / 4 } else { cfg.head_dim };
    let t = if stride <= 8 {
        8u32
    } else if stride <= 16 {
        16u32
    } else if stride <= 32 {
        32u32
    } else {
        256u32
    };
    let sg = t <= 32 && use_subgroups(ctx);
    let x_f16 = cfg.dtype == DType::F16;
    let spec = Spec::new()
        .u32("GRP", t)
        .bool("VEC4", vec4)
        .bool("X_F16", x_f16)
        .bool("OUT_BNHD", cfg.out_bnhd)
        .f16(x_f16)
        .subgroups(sg);
    let kern = ctx.kernel(&FLASH_BWD_D, spec)?;
    let p = Params::new().uz(total)?.uz(cfg.heads)?.uz(cfg.n_q)?.uz(stride)?;
    ctx.dispatch(&kern, &[o, grad_o, d_buf], &p, ctx.grid_1d(total as u64, 256 / t)?)
}

/// Fused FlashAttention-2 backward pass (`dQ`, `dK`, `dV`) without materialising `[B, H, N_q, N_kv]`.
///
/// Runs `flash_attn_bwd_d` (`D = sum(dO * O)`), then disjoint atomic-free `bwd_dq` (if `grads.dq` is
/// `Some`) and `bwd_dkv` (if `grads.dk` or `grads.dv` is `Some`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attn_backward(
    ctx: &GpuContext,
    q: &wgpu::Buffer,
    k: &wgpu::Buffer,
    v: &wgpu::Buffer,
    o: &wgpu::Buffer,
    grad_o: &wgpu::Buffer,
    lse: &wgpu::Buffer,
    grads: FlashAttnGradOut<'_>,
    cfg: FlashAttnConfig,
) -> Result<()> {
    let op = "flash_attn_bwd";
    if grads.dq.is_none() && grads.dk.is_none() && grads.dv.is_none() {
        return Ok(());
    }
    let need = if grads.dk.is_some() || grads.dv.is_some() { 8 } else { 7 };
    if (ctx.caps().max_storage_buffers as usize) < need {
        return Err(GpuError::Limit(format!(
            "{op}: requires {need} storage buffers, adapter supports {}",
            ctx.caps().max_storage_buffers
        )));
    }
    let (cfg, q_elems, kv_elems) = validate_common(ctx, cfg, op)?;
    let lse_elems = prod(&[cfg.b, cfg.heads, cfg.n_q])?;
    check_storage_buf(q, q_elems, cfg.dtype, op)?;
    check_storage_buf(k, kv_elems, cfg.dtype, op)?;
    check_storage_buf(v, kv_elems, cfg.dtype, op)?;
    check_storage_buf(o, q_elems, cfg.dtype, op)?;
    check_storage_buf(grad_o, q_elems, cfg.dtype, op)?;
    check_storage_buf(lse, lse_elems, DType::F32, op)?;
    if let Some(dq) = grads.dq {
        check_storage_buf(dq, q_elems, cfg.dtype, op)?;
    }
    if let Some(dk) = grads.dk {
        check_storage_buf(dk, kv_elems, cfg.dtype, op)?;
    }
    if let Some(dv) = grads.dv {
        check_storage_buf(dv, kv_elems, cfg.dtype, op)?;
    }
    if q_elems == 0 || kv_elems == 0 {
        if q_elems > 0
            && let Some(dq) = grads.dq
        {
            strided::fill_words(ctx, dq, (q_elems * cfg.dtype.size()).div_ceil(4), 0, 0)?;
        }
        if kv_elems > 0 {
            let kv_words = (kv_elems * cfg.dtype.size()).div_ceil(4);
            if let Some(dk) = grads.dk {
                strided::fill_words(ctx, dk, kv_words, 0, 0)?;
            }
            if let Some(dv) = grads.dv {
                strided::fill_words(ctx, dv, kv_words, 0, 0)?;
            }
        }
        return Ok(());
    }

    let d_buf = ctx.alloc(DType::F32.bytes(lse_elems))?;
    dispatch_bwd_d(ctx, o, grad_o, d_buf.raw(), cfg)?;

    let use_coop = bwd_coop::can_use_coop(ctx, cfg);
    let use_tiled = cfg.head_dim <= TILED_MAX_HD && cfg.head_dim.is_multiple_of(4);
    if let Some(dq) = grads.dq {
        if use_coop {
            bwd_coop::dispatch_bwd_dq_coop(ctx, q, k, v, grad_o, lse, d_buf.raw(), dq, cfg)?;
        } else if use_tiled {
            bwd_scalar::dispatch_bwd_dq_scalar(ctx, q, k, v, grad_o, lse, d_buf.raw(), dq, cfg)?;
        } else {
            bwd_scalar::dispatch_bwd_dq_gen(ctx, q, k, v, grad_o, lse, d_buf.raw(), dq, cfg)?;
        }
    }
    if grads.dk.is_some() || grads.dv.is_some() {
        if use_coop {
            bwd_coop::dispatch_bwd_dkv_coop(ctx, q, k, v, grad_o, lse, d_buf.raw(), grads.dk, grads.dv, cfg)?;
        } else if use_tiled && bwd_scalar::can_use_dkv_tiled(ctx, cfg) {
            bwd_scalar::dispatch_bwd_dkv_scalar(
                ctx,
                q,
                k,
                v,
                grad_o,
                lse,
                d_buf.raw(),
                grads.dk,
                grads.dv,
                cfg,
            )?;
        } else {
            bwd_scalar::dispatch_bwd_dkv_gen(
                ctx,
                q,
                k,
                v,
                grad_o,
                lse,
                d_buf.raw(),
                grads.dk,
                grads.dv,
                cfg,
            )?;
        }
    }
    Ok(())
}
