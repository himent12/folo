//! FlashAttention backward pass orchestration and row-dot helper `D[b, h, q] = sum_d dO * O`.

use std::fmt::Write as _;

use super::{
    FlashAttnConfig, FlashAttnGradOut, KeyMask, TILED_MAX_HD, bwd_coop, bwd_scalar, check_no_rw_alias,
    scalar_x_prelude, validate_common, validate_key_mask, vec4_x_prelude,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::{
    WGSL_MAIN_1D, check_storage_buf, check_storage_bufs, check_storage_slots, emit_binds, prod, push_uz,
    strided, use_subgroups,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

static FLASH_BWD_D: KernelDef =
    KernelDef::generated("flash_attn_bwd_d", &[R, R, RW], |s| gen_bwd_d(s, false));
static FLASH_BWD_D_LD: KernelDef =
    KernelDef::generated("flash_attn_bwd_d_ld", &[R, R, R, RW], |s| gen_bwd_d(s, true));

pub(super) static BWD_D_DEFS: &[&KernelDef] = &[&FLASH_BWD_D, &FLASH_BWD_D_LD];

fn clamp_t(spec: &Spec) -> u32 {
    match spec.get_u32("GRP", 16) {
        8 | 16 | 32 | 256 => spec.get_u32("GRP", 16),
        _ => 16,
    }
}

fn gen_bwd_d(spec: &Spec, pack_ld: bool) -> String {
    let t = clamp_t(spec);
    let sg = spec.is_subgroups() && t <= 32;
    let x_f16 = spec.is_f16() && spec.get_bool("X_F16");
    let vec4 = spec.get_bool("VEC4");
    let out_bnhd = spec.get_bool("OUT_BNHD");
    let items_per_wg = 256 / t;

    let mut s = String::with_capacity(1536);
    s.push_str(&if vec4 { vec4_x_prelude(x_f16) } else { scalar_x_prelude(x_f16) });
    let elem_ty = if vec4 { "XV" } else { "XE" };
    if pack_ld {
        s.push_str(&emit_binds(&[("O", elem_ty), ("DO", elem_ty), ("LSE", "f32")], &[("LD", "vec2<f32>")]));
    } else {
        s.push_str(&emit_binds(&[("O", elem_ty), ("DO", elem_ty)], &[("D", "f32")]));
    }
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
        "{WGSL_MAIN_1D}\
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
    let store = |val: &str| {
        if pack_ld { format!("LD[row] = vec2<f32>(LSE[row], {val});") } else { format!("D[row] = {val};") }
    };
    if sg {
        let mut m = 1u32;
        while m < t {
            let _ = writeln!(s, "  acc += subgroupShuffleXor(acc, {m}u);");
            m <<= 1;
        }
        let _ = writeln!(s, "  if (valid && lg == 0u) {{ {} }}", store("acc"));
    } else {
        let _ = writeln!(
            s,
            "  sh[lid] = acc; workgroupBarrier();\n\
             \x20 for (var st = {}u; st > 0u; st >>= 1u) {{\n\
             \x20   if (lg < st) {{ sh[lid] += sh[lid + st]; }}\n\
             \x20   workgroupBarrier();\n\
             \x20 }}\n\
             \x20 if (valid && lg == 0u) {{ {} }}",
            t / 2,
            store("sh[lid]")
        );
    }
    let _ = writeln!(s, "}}");
    s
}

fn dispatch_bwd_d(
    ctx: &GpuContext,
    o: &wgpu::Buffer,
    grad_o: &wgpu::Buffer,
    lse_pack: Option<&wgpu::Buffer>,
    out_buf: &wgpu::Buffer,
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
    let p = push_uz(Params::new(), &[total, cfg.heads, cfg.n_q, stride])?;
    let grid = ctx.grid_1d(total as u64, 256 / t)?;
    if let Some(lse) = lse_pack {
        let kern = ctx.kernel(&FLASH_BWD_D_LD, spec)?;
        ctx.dispatch(&kern, &[o, grad_o, lse, out_buf], &p, grid)
    } else {
        let kern = ctx.kernel(&FLASH_BWD_D, spec)?;
        ctx.dispatch(&kern, &[o, grad_o, out_buf], &p, grid)
    }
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
    flash_attn_backward_masked(ctx, q, k, v, o, grad_o, lse, None, grads, cfg)
}

/// [`flash_attn_backward`] with an optional broadcast per-window binary key-padding mask ([`KeyMask`]).
///
/// Packs `(LSE, D)` into one interleaved `vec2<f32>` buffer via `flash_attn_bwd_d_ld` when
/// `key_mask.is_some()` so both `bwd_dq` (7 bindings) and `bwd_dkv` (8 bindings) stay strictly
/// within the 8-storage-buffer WebGPU baseline.
#[allow(clippy::too_many_arguments)]
pub fn flash_attn_backward_masked(
    ctx: &GpuContext,
    q: &wgpu::Buffer,
    k: &wgpu::Buffer,
    v: &wgpu::Buffer,
    o: &wgpu::Buffer,
    grad_o: &wgpu::Buffer,
    lse: &wgpu::Buffer,
    key_mask: Option<KeyMask<'_>>,
    grads: FlashAttnGradOut<'_>,
    cfg: FlashAttnConfig,
) -> Result<()> {
    let op = "flash_attn_bwd";
    if grads.dq.is_none() && grads.dk.is_none() && grads.dv.is_none() {
        return Ok(());
    }
    check_storage_slots(ctx, if grads.dk.is_some() || grads.dv.is_some() { 8 } else { 7 }, op)?;
    let (cfg, q_elems, kv_elems) = validate_common(ctx, cfg, op)?;
    validate_key_mask(key_mask, cfg, op)?;
    let lse_elems = prod(&[cfg.b, cfg.heads, cfg.n_q])?;
    check_storage_bufs(
        &[
            (q, q_elems, cfg.dtype),
            (k, kv_elems, cfg.dtype),
            (v, kv_elems, cfg.dtype),
            (o, q_elems, cfg.dtype),
            (grad_o, q_elems, cfg.dtype),
            (lse, lse_elems, DType::F32),
        ],
        op,
    )?;
    for (buf, elems) in [(grads.dq, q_elems), (grads.dk, kv_elems), (grads.dv, kv_elems)] {
        if let Some(b) = buf {
            check_storage_buf(b, elems, cfg.dtype, op)?;
        }
    }
    let reads_arr: [&wgpu::Buffer; 7];
    let reads: &[&wgpu::Buffer] = if let Some(km) = key_mask {
        reads_arr = [q, k, v, o, grad_o, lse, km.buf];
        &reads_arr
    } else {
        reads_arr = [q, k, v, o, grad_o, lse, q];
        &reads_arr[..6]
    };
    let mut writes_arr = [q; 3];
    let mut n_writes = 0usize;
    for b in [grads.dq, grads.dk, grads.dv].into_iter().flatten() {
        writes_arr[n_writes] = b;
        n_writes += 1;
    }
    check_no_rw_alias(reads, &writes_arr[..n_writes], op)?;
    if q_elems == 0 || kv_elems == 0 {
        for (buf, elems) in [(grads.dq, q_elems), (grads.dk, kv_elems), (grads.dv, kv_elems)] {
            if elems > 0
                && let Some(b) = buf
            {
                strided::fill_words(ctx, b, (elems * cfg.dtype.size()).div_ceil(4), 0, 0)?;
            }
        }
        return Ok(());
    }

    let (stats_buf, bwd_in, num_win);
    if let Some(km) = key_mask {
        let ld_elems = prod(&[lse_elems, 2])?;
        stats_buf = ctx.alloc(DType::F32.bytes(ld_elems))?;
        dispatch_bwd_d(ctx, o, grad_o, Some(lse), stats_buf.raw(), cfg)?;
        bwd_in = [q, k, v, grad_o, stats_buf.raw(), km.buf];
        num_win = Some(km.num_win);
    } else {
        stats_buf = ctx.alloc(DType::F32.bytes(lse_elems))?;
        dispatch_bwd_d(ctx, o, grad_o, None, stats_buf.raw(), cfg)?;
        bwd_in = [q, k, v, grad_o, lse, stats_buf.raw()];
        num_win = None;
    }

    let has_km = num_win.is_some();
    let use_coop = bwd_coop::can_use_coop(ctx, cfg, has_km);
    let use_tiled = cfg.head_dim <= TILED_MAX_HD && cfg.head_dim.is_multiple_of(4);
    if let Some(dq) = grads.dq {
        if use_coop {
            bwd_coop::dispatch_bwd_dq_coop(ctx, bwd_in, dq, cfg, num_win)?;
        } else if use_tiled {
            bwd_scalar::dispatch_bwd_dq_scalar(ctx, bwd_in, dq, cfg, num_win)?;
        } else {
            bwd_scalar::dispatch_bwd_dq_gen(ctx, bwd_in, dq, cfg, num_win)?;
        }
    }
    if grads.dk.is_some() || grads.dv.is_some() {
        if use_coop {
            bwd_coop::dispatch_bwd_dkv_coop(ctx, bwd_in, grads.dk, grads.dv, cfg, num_win)?;
        } else if use_tiled && bwd_scalar::can_use_dkv_tiled(ctx, cfg) {
            bwd_scalar::dispatch_bwd_dkv_scalar(ctx, bwd_in, grads.dk, grads.dv, cfg, num_win)?;
        } else {
            bwd_scalar::dispatch_bwd_dkv_gen(ctx, bwd_in, grads.dk, grads.dv, cfg, num_win)?;
        }
    }
    Ok(())
}
