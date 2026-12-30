//! ViT QKV head split and pack with the `qkv` layer's bias fused in (`vit_qkv_split_bias`, `vit_qkv_pack_bias_bwd`).
//!
//! `y = x W + b` before attention otherwise costs two more passes over `[B, N, 3 * C]`, the widest activation of the
//! block next to the MLP's: the bias add in forward and the sum over tokens for `b`'s gradient in backward. The split
//! and the pack read and write every one of those elements anyway, so here they add the bias and sum its gradient on
//! the way. Both do the arithmetic in `F32` and round once to the storage dtype; the pack also takes `F32` gradients for
//! an `F16` `dQKV`, so that the bias sum sees them unrounded.

use std::fmt::Write as _;

use super::shader::{gen_split, wgsl_window_params, wgsl_window_src};
use super::{QkvPlan, VitQkvConfig, check_no_rw_alias, plan_qkv, qkv_params};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::gemm::check_dtype;
use crate::kernels::layer_norm::{DWB_MIN_CHUNK, DWB_SPLIT_MIN_OUTER};
use crate::kernels::{
    check_storage_buf, check_storage_slots, check_u32_span, emit_binds, prod, push_uz, spec_opt_flags,
    split_k_plan, split_sum, typed_io, wgsl_sum8_col,
};
use crate::pipeline::{Access, KernelDef, Spec};

use Access::{Read as R, ReadWrite as RW};

static VIT_QKV_SPLIT_BIAS: KernelDef =
    KernelDef::generated("vit_qkv_split_bias", &[R, R, RW, RW, RW], |s| gen_split(s, true));
static VIT_QKV_PACK_BIAS_BWD: KernelDef =
    KernelDef::generated("vit_qkv_pack_bias_bwd", &[R, R, R, RW, RW], gen_pack_bias_bwd);

pub(crate) static BIAS_DEFS: &[&KernelDef] = &[&VIT_QKV_SPLIT_BIAS, &VIT_QKV_PACK_BIAS_BWD];

fn gen_pack_bias_bwd(s: &Spec) -> String {
    let (vec4, windowed) = (s.get_bool("VEC4"), s.get_bool("WINDOWED"));
    let v = if vec4 { "vec4<f32>" } else { "f32" };
    let base = if windowed { 11 } else { 4 };
    let mut w = typed_io("EG", "VE", None, s.get_bool("G_F16"), vec4);
    w.push_str(&typed_io("E", "VD", Some("OUT"), s.get_bool("T_F16"), vec4));
    let _ = write!(
        w,
        "alias V = {v};\n{}\
         var<workgroup> sh_q: array<V, 256>;\n\
         var<workgroup> sh_k: array<V, 256>;\n\
         var<workgroup> sh_v: array<V, 256>;\n\
         @compute @workgroup_size(32, 8)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         \x20 let g = wid.y * nwg.x + wid.x;\n\
         \x20 let rows = pu(0u); let total_n = pu(1u); let heads = pu(2u); let hd_u = pu(3u); let c_u = heads * hd_u;\n\
         {}\
         \x20 let col_groups = pu({base}u); let splits = pu({}u); let chunk = pu({}u);\n\
         \x20 let sidx = g / col_groups; let col = (g % col_groups) * 32u + lid.x;\n\
         \x20 let valid = sidx < splits && col < c_u;\n\
         \x20 let hi = col / hd_u; let j = col - hi * hd_u;\n\
         \x20 var aq = V(0.0); var ak = V(0.0); var av = V(0.0);\n\
         \x20 if (valid) {{\n\
         \x20   let start = sidx * chunk; let end = min(start + chunk, rows);\n\
         \x20   for (var bn = start + lid.y; bn < end; bn += 8u) {{\n\
         \x20     let bi = bn / total_n; let tok = bn - bi * total_n;\n",
        emit_binds(&[("DQ", "EG"), ("DK", "EG"), ("DV", "EG")], &[("D_QKV", "E"), ("PART_B", "V")]),
        if windowed { wgsl_window_params() } else { "" },
        base + 1,
        base + 2,
    );
    if windowed {
        let _ = write!(
            w,
            "      var vq = V(0.0); var vk = V(0.0); var vv = V(0.0);\n\
             \x20     if (tok >= num_reg) {{\n\
             {}\
             \x20       vq = VE(DQ[src]); vk = VE(DK[src]); vv = VE(DV[src]);\n\
             \x20     }} else {{\n\
             \x20       for (var wi = 0u; wi < num_win; wi += 1u) {{\n\
             \x20         let src = (((bi * num_win + wi) * heads + hi) * seq_w + tok) * hd_u + j;\n\
             \x20         vq += VE(DQ[src]); vk += VE(DK[src]); vv += VE(DV[src]);\n\
             \x20       }}\n\
             \x20     }}\n",
            wgsl_window_src(),
        );
    } else {
        w.push_str(
            "      let src = ((bi * heads + hi) * total_n + tok) * hd_u + j;\n\
             \x20     let vq = VE(DQ[src]); let vk = VE(DK[src]); let vv = VE(DV[src]);\n",
        );
    }
    let _ = write!(
        w,
        "      let dst = bn * (3u * c_u) + col;\n\
         \x20     D_QKV[dst] = OUT(vq); D_QKV[dst + c_u] = OUT(vk); D_QKV[dst + 2u * c_u] = OUT(vv);\n\
         \x20     aq += vq; ak += vk; av += vv;\n\
         \x20   }}\n\
         \x20 }}\n\
         \x20 let slot = lid.y * 32u + lid.x; sh_q[slot] = aq; sh_k[slot] = ak; sh_v[slot] = av;\n\
         \x20 workgroupBarrier();\n\
         \x20 if (lid.y == 0u && valid) {{\n\
         \x20   let p = sidx * (3u * c_u) + col;\n\
         \x20   PART_B[p] = {};\n\
         \x20   PART_B[p + c_u] = {};\n\
         \x20   PART_B[p + 2u * c_u] = {};\n\
         \x20 }}\n\
         }}\n",
        wgsl_sum8_col("sh_q"),
        wgsl_sum8_col("sh_k"),
        wgsl_sum8_col("sh_v"),
    );
    w
}

/// [`super::vit_qkv_split_fwd`] of `qkv + bias`, for a `[3 * C]` bias of either dtype. Five storage buffers.
pub fn vit_qkv_split_bias_fwd(
    ctx: &GpuContext,
    qkv: &wgpu::Buffer,
    bias: (&wgpu::Buffer, DType),
    outs: [&wgpu::Buffer; 3],
    cfg: VitQkvConfig,
) -> Result<()> {
    const OP: &str = "vit_qkv_split_bias";
    let pl = plan_qkv(ctx, cfg, OP)?;
    check_storage_slots(ctx, 5, OP)?;
    check_dtype(ctx, bias.1, OP)?;
    check_storage_buf(qkv, pl.qkv_elems, cfg.dtype, OP)?;
    check_storage_buf(bias.0, prod(&[3, cfg.heads, cfg.head_dim])?, bias.1, OP)?;
    for b in outs {
        check_storage_buf(b, pl.out_elems, cfg.dtype, OP)?;
    }
    check_no_rw_alias(&[qkv, bias.0], &outs, OP)?;
    if pl.total_out_u == 0 {
        return Ok(());
    }
    let b_f16 = bias.1 == DType::F16;
    let spec =
        Spec::new().bool("WINDOWED", pl.windowed).bool("VEC4", pl.vec4).f16(cfg.dtype == DType::F16 || b_f16);
    let spec = spec_opt_flags(spec, &[("T_F16", cfg.dtype == DType::F16), ("B_F16", b_f16)]);
    let k = ctx.kernel(&VIT_QKV_SPLIT_BIAS, spec)?;
    let p = qkv_params(pl.total_out_u, cfg, &pl)?;
    ctx.dispatch(&k, &[qkv, bias.0, outs[0], outs[1], outs[2]], &p, ctx.grid_1d(pl.total_out_u as u64, 256)?)
}

/// `(col_groups, splits, chunk)`: how [`vit_qkv_pack_bias_bwd`] divides the `[B * N, C]` rows and columns.
fn pack_split(cfg: VitQkvConfig, pl: &QkvPlan, rows: usize) -> (usize, usize, usize) {
    let col_groups = (cfg.heads * pl.hd_u).div_ceil(32);
    let (splits, chunk) = split_k_plan(col_groups, rows, DWB_SPLIT_MIN_OUTER, DWB_MIN_CHUNK, usize::MAX);
    (col_groups, splits, chunk)
}

/// [`super::vit_qkv_pack_bwd`] of all three gradients, plus the bias gradient (`F32`, `[3 * C]`) from the same read.
/// The gradients may be `F32` when `d_qkv` (`cfg.dtype`) is `F16`: the sum then runs over the unrounded values. Five
/// storage buffers, no subgroups; the partial bias rows are summed by `split_col_sum_finish`.
pub fn vit_qkv_pack_bias_bwd(
    ctx: &GpuContext,
    (grads, g_dtype): ([&wgpu::Buffer; 3], DType),
    d_qkv: &wgpu::Buffer,
    d_bias: &wgpu::Buffer,
    cfg: VitQkvConfig,
) -> Result<()> {
    const OP: &str = "vit_qkv_pack_bias_bwd";
    let pl = plan_qkv(ctx, cfg, OP)?;
    check_storage_slots(ctx, 5, OP)?;
    check_dtype(ctx, g_dtype, OP)?;
    let c3 = prod(&[3, cfg.heads, cfg.head_dim])?;
    for b in grads {
        check_storage_buf(b, pl.out_elems, g_dtype, OP)?;
    }
    check_storage_buf(d_qkv, pl.qkv_elems, cfg.dtype, OP)?;
    check_storage_buf(d_bias, c3, DType::F32, OP)?;
    check_no_rw_alias(&grads, &[d_qkv, d_bias], OP)?;
    let rows = prod(&[cfg.b, cfg.n])?;
    if rows == 0 {
        return crate::kernels::strided::fill_words(ctx, d_bias, c3, 0, 0);
    }
    let (col_groups, splits, chunk) = pack_split(cfg, &pl, rows);
    check_u32_span(prod(&[splits, chunk])?, OP)?;
    let (g_f16, t_f16) = (g_dtype == DType::F16, cfg.dtype == DType::F16);
    let spec = Spec::new().bool("WINDOWED", pl.windowed).bool("VEC4", pl.vec4).f16(g_f16 || t_f16);
    let k =
        ctx.kernel(&VIT_QKV_PACK_BIAS_BWD, spec_opt_flags(spec, &[("G_F16", g_f16), ("T_F16", t_f16)]))?;
    let p = push_uz(qkv_params(rows, cfg, &pl)?, &[col_groups, splits, chunk])?;
    let grid = ctx.grid_1d(prod(&[splits, col_groups])? as u64 * 256, 256)?;
    split_sum::run_split_sum_pair(ctx, splits, c3, (d_bias, None), |part, _| {
        ctx.dispatch(&k, &[grads[0], grads[1], grads[2], d_qkv, part], &p, grid)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qkv_bias_kernels_are_portable() {
        for (windowed, vec4) in [(false, false), (false, true), (true, false), (true, true)] {
            for def in BIAS_DEFS {
                let spec = Spec::new().bool("WINDOWED", windowed).bool("VEC4", vec4);
                let _ = crate::pipeline::portable_wgsl(def, spec);
            }
        }
    }
}
