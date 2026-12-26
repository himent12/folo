//! Single-dispatch, WebGPU-portable fused `GroupNorm + optional AdaGN/FiLM + optional GELU/SiLU` kernel
//! (`adagn_act`) over dense NCHW `[B, C, H, W]`.
//!
//! Designed for inference paths (e.g. `FlowWorldModel`, `DiTWorldModel`, `FoloOmniModel`):
//! - One 256-thread workgroup per `(batch, group)` using 32-wide subgroup reductions on register-cached
//!   groups (`CACHE = true`, matching `gn_fwd` bit-for-bit on native GPUs), while streaming groups
//!   (`CACHE = false`) and non-subgroup/WebGPU adapters use a balanced 256-thread shared-memory binary tree
//!   (100% WebGPU/wasm32 portable).
//! - Six storage buffer bindings (`X`, `GAMMA`, `BETA`, `FILM_SCALE`, `FILM_SHIFT`, `Y`; fits within the
//!   8-buffer WebGPU baseline) and zero intermediate stats buffer allocation or writes.
//! - Register-cached single-read path when per-group units `<= 1024` (`M <= 4096` with `vec4`, `M <= 1024`
//!   scalar); streaming anchor-shifted moments + Chan tree merge for larger groups (2 global reads +
//!   1 global write total) with `ldexp` scale guards for extreme magnitudes.

use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::kernels::layer_norm::{REDUCE_EXTRA_PORTABLE, REDUCE_EXTRA_SG, check_eps, check_param_buf};
use crate::kernels::{
    WGSL_CHAN_MERGE, check_storage_bufs, check_storage_slots, check_strided_param_buf, check_u32_span,
    emit_binds, prod, push_f, push_uz, scalar_io, spec_opt_flags, use_subgroups, vec_prelude_for,
    wg256_entry, wg256_reduce_sum_fn, wgsl_sh_decls,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

/// Max per-group units (`M / 4` when `VEC4`, else `M`) cached in per-thread registers (4 units × 256 threads).
const ADAGN_CACHE_MAX: usize = 1024;

/// Fused activation epilogue for [`group_norm_film_act`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AdagnAct {
    /// No activation (identity).
    #[default]
    None = 0,
    /// Tanh-approximated GELU (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`).
    Gelu = 1,
    /// SiLU / Swish (`x * sigmoid(x)`).
    Silu = 2,
}

impl AdagnAct {
    /// WGSL specialisation code (`0 = None`, `1 = Gelu`, `2 = Silu`).
    pub const fn code(self) -> u32 {
        self as u32
    }
}

/// Per-`(batch, channel)` FiLM modulation buffer with element `offset` and per-sample `row_stride`
/// (channel stride is 1). Supports contiguous `[B, C]` / `[B, C, 1, 1]` buffers as well as zero-copy
/// strided slices from `[B, 2 * C]` projections.
#[derive(Clone, Copy)]
pub struct AdagnFilmBuf<'a> {
    /// Storage buffer holding FiLM parameters.
    pub buf: &'a wgpu::Buffer,
    /// Element dtype (`F32`, or `F16` when activation dtype is `F16`).
    pub dtype: DType,
    /// Element offset of sample `0`, channel `0`.
    pub offset: usize,
    /// Element stride between consecutive batch samples (`>= channels`, or `0` for broadcast).
    pub row_stride: usize,
}

impl<'a> AdagnFilmBuf<'a> {
    /// Wraps a dense `[B, C]` buffer starting at element 0.
    pub const fn dense(buf: &'a wgpu::Buffer, dtype: DType, channels: usize) -> Self {
        Self { buf, dtype, offset: 0, row_stride: channels }
    }
}

/// Shape, precision, and epilogue parameters for [`group_norm_film_act`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdagnActConfig {
    /// Batch size `B`.
    pub batch: usize,
    /// Channel count `C` (must be positive and divisible by `num_groups`).
    pub channels: usize,
    /// Spatial height `H` (must be positive).
    pub height: usize,
    /// Spatial width `W` (must be positive).
    pub width: usize,
    /// Number of Channel groups `G` (must be positive and divide `channels`).
    pub num_groups: usize,
    /// Variance epsilon (`>= 0.0`, finite).
    pub eps: f32,
    /// Optional fused activation epilogue.
    pub act: AdagnAct,
    /// Storage dtype of `x` and `y` (`F32` or `F16`; statistics and math run in `F32`).
    pub dtype: DType,
}

use Access::{Read as R, ReadWrite as RW};

pub(super) static ADAGN_ACT: KernelDef =
    KernelDef::generated("adagn_act", &[R, R, R, R, R, RW], gen_adagn_act);

fn gen_reduce_chan_max(cache: bool) -> &'static str {
    if cache {
        "fn reduce_chan_max(lid: u32, sgid: u32, lane: u32, st: vec3<f32>, am: f32) -> vec4<f32> {\n\
         \x20   return vec4<f32>(st, am);\n\
         }\n"
    } else {
        "fn reduce_chan_max(lid: u32, sgid: u32, lane: u32, st: vec3<f32>, am: f32) -> vec4<f32> {\n\
         \x20   sh_a[lid] = st.x; sh_b[lid] = st.y; sh_c[lid] = st.z; sh_d[lid] = am;\n\
         \x20   workgroupBarrier();\n\
         \x20   for (var step = 128u; step > 0u; step >>= 1u) {\n\
         \x20       if (lid < step) {\n\
         \x20           let mg = chan_merge(\n\
         \x20               sh_a[lid], sh_b[lid], sh_c[lid],\n\
         \x20               sh_a[lid + step], sh_b[lid + step], sh_c[lid + step],\n\
         \x20           );\n\
         \x20           sh_a[lid] = mg.x; sh_b[lid] = mg.y; sh_c[lid] = mg.z;\n\
         \x20           sh_d[lid] = max(sh_d[lid], sh_d[lid + step]);\n\
         \x20       }\n\
         \x20       workgroupBarrier();\n\
         \x20   }\n\
         \x20   if (lid == 0u) { sh_u4 = vec4<f32>(sh_a[0], sh_b[0], sh_c[0], sh_d[0]); }\n\
         \x20   return workgroupUniformLoad(&sh_u4);\n\
         }\n"
    }
}

fn gen_adagn_act(spec: &Spec) -> String {
    let (half, cache) = (spec.is_f16(), spec.get_bool("CACHE"));
    // Subgroups apply strictly to register-cached groups (matching `gn_fwd` bit-for-bit); streaming groups
    // keep the balanced 256-thread shared-memory binary Chan tree to preserve opposing-half cancellation.
    let sg = spec.is_subgroups() && cache;
    let n = if sg { 8 } else { 256 };
    let extra = if sg { REDUCE_EXTRA_SG } else { REDUCE_EXTRA_PORTABLE };
    let chan_sh =
        if cache { "" } else { "var<workgroup> sh_d: array<f32, 256>;\nvar<workgroup> sh_u4: vec4<f32>;\n" };
    format!(
        "{}{}{}{}{}{}{}var<workgroup> sh_u: vec2<f32>;\n{chan_sh}{}{}{WGSL_CHAN_MERGE}{}{}{}",
        vec_prelude_for(spec),
        scalar_io("PG", "PGL", None, half && spec.get_bool("G_F16")),
        scalar_io("PB", "PBL", None, half && spec.get_bool("B_F16")),
        scalar_io("PFS", "PFSL", None, half && spec.get_bool("FS_F16")),
        scalar_io("PFB", "PFBL", None, half && spec.get_bool("FB_F16")),
        emit_binds(
            &[("X", "E"), ("GAMMA", "PG"), ("BETA", "PB"), ("FILM_SCALE", "PFS"), ("FILM_SHIFT", "PFB")],
            &[("Y", "E")],
        ),
        wgsl_sh_decls(&["sh_a", "sh_b", "sh_c"], "f32", n),
        wg256_reduce_sum_fn("reduce_sum1", "sh_a", sg, true),
        extra,
        gen_reduce_chan_max(cache),
        include_str!("../../shaders/adagn_act.wgsl"),
        wg256_entry("adagn_act_run", sg),
    )
}

/// Single-dispatch fused `GroupNorm + optional AdaGN/FiLM + optional GELU/SiLU` over dense NCHW `[B, C, H, W]`:
///
/// `z = (x - mean) * rsqrt(var + eps)`
/// `y = act((z * gamma[c] + beta[c]) * (1 + film_scale[b, c]) + film_shift[b, c])`
///
/// Missing `gamma`/`beta`/`film_scale`/`film_shift` act as identities (`1`, `0`, `0`, `0`).
/// Accumulates in `F32` for both `F32` and `F16` storage buffers, using 32-wide subgroup reductions on
/// register-cached groups (`units <= 1024`) when supported (`use_subgroups(ctx)`) and a balanced 256-thread
/// zero-subgroup shared-memory binary tree on streaming groups and non-subgroup adapters.
#[allow(clippy::too_many_arguments)]
pub fn group_norm_film_act(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    gamma: Option<(&wgpu::Buffer, DType)>,
    beta: Option<(&wgpu::Buffer, DType)>,
    film_scale: Option<AdagnFilmBuf<'_>>,
    film_shift: Option<AdagnFilmBuf<'_>>,
    y: &wgpu::Buffer,
    cfg: AdagnActConfig,
) -> Result<()> {
    const OP: &str = "adagn_act";
    check_dtype(ctx, cfg.dtype, OP)?;
    check_eps(cfg.eps, OP)?;
    check_storage_slots(ctx, 6, OP)?;
    if cfg.num_groups == 0
        || cfg.channels == 0
        || !cfg.channels.is_multiple_of(cfg.num_groups)
        || cfg.height == 0
        || cfg.width == 0
    {
        return Err(GpuError::Shape(format!(
            "{OP}: invalid NCHW/groups (B={}, C={}, H={}, W={}, G={})",
            cfg.batch, cfg.channels, cfg.height, cfg.width, cfg.num_groups
        )));
    }
    let hw = prod(&[cfg.height, cfg.width])?;
    let cpg = cfg.channels / cfg.num_groups;
    let m = prod(&[cpg, hw])?;
    let ng = prod(&[cfg.batch, cfg.num_groups])?;
    let total = prod(&[ng, m])?;
    check_storage_bufs(&[(x, total, cfg.dtype), (y, total, cfg.dtype)], OP)?;
    check_param_buf(ctx, gamma, cfg.channels, cfg.dtype, OP)?;
    check_param_buf(ctx, beta, cfg.channels, cfg.dtype, OP)?;
    for f in [film_scale, film_shift] {
        check_strided_param_buf(
            ctx,
            f.map(|x| (x.buf, x.dtype, x.offset, x.row_stride)),
            cfg.batch,
            cfg.channels,
            cfg.dtype,
            false,
            OP,
        )?;
    }
    if total == 0 {
        return Ok(());
    }

    let vec4 = m.is_multiple_of(4);
    let hw_vec4 = vec4 && hw.is_multiple_of(4);
    let units = if vec4 { m / 4 } else { m };
    let hw_or_hwu = if hw_vec4 { hw / 4 } else { hw };
    check_u32_span(prod(&[ng, units])?, OP)?;
    check_u32_span(m, OP)?;
    check_u32_span(cfg.channels, OP)?;
    check_u32_span(
        units.checked_add(1024).ok_or_else(|| GpuError::Limit(format!("{OP}: units span overflows")))?,
        OP,
    )?;
    check_u32_span(
        hw_or_hwu
            .checked_add(1024)
            .ok_or_else(|| GpuError::Limit(format!("{OP}: spatial span overflows")))?,
        OP,
    )?;

    let cache = units <= ADAGN_CACHE_MAX;
    let spec = spec_opt_flags(
        Spec::new()
            .bool("VEC4", vec4)
            .bool("HW_VEC4", hw_vec4)
            .bool("CACHE", cache)
            .bool("HAS_GAMMA", gamma.is_some())
            .bool("HAS_BETA", beta.is_some())
            .bool("HAS_FS", film_scale.is_some())
            .bool("HAS_FB", film_shift.is_some())
            .u32("ACT", cfg.act.code())
            .f16(cfg.dtype == DType::F16)
            .subgroups(use_subgroups(ctx) && cache),
        &[
            ("G_F16", gamma.is_some_and(|(_, dt)| dt == DType::F16)),
            ("B_F16", beta.is_some_and(|(_, dt)| dt == DType::F16)),
            ("FS_F16", film_scale.is_some_and(|f| f.dtype == DType::F16)),
            ("FB_F16", film_shift.is_some_and(|f| f.dtype == DType::F16)),
        ],
    );

    let k = ctx.kernel(&ADAGN_ACT, spec)?;
    let (fs_off, fs_stride) = film_scale.map_or((0, 0), |f| (f.offset, f.row_stride));
    let (fb_off, fb_stride) = film_shift.map_or((0, 0), |f| (f.offset, f.row_stride));
    let p = push_uz(
        push_f(
            push_uz(Params::new(), &[ng, units, cpg, hw_or_hwu, cfg.num_groups])?,
            &[(1.0 / m as f64) as f32, cfg.eps, cfg.eps.sqrt()],
        ),
        &[256 / hw_or_hwu, 256 % hw_or_hwu, fs_off, fs_stride, fb_off, fb_stride],
    )?;
    let d = ctx.dummy();
    ctx.dispatch(
        &k,
        &[
            x,
            gamma.map_or(d, |(b, _)| b),
            beta.map_or(d, |(b, _)| b),
            film_scale.map_or(d, |f| f.buf),
            film_shift.map_or(d, |f| f.buf),
            y,
        ],
        &p,
        ctx.grid_1d(ng as u64 * 256, 256)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adagn_act_wgsl_is_portable_without_subgroups() {
        for f16 in [false, true] {
            for cache in [true, false] {
                for (vec4, hw_vec4) in [(true, true), (true, false), (false, false)] {
                    for has_film in [false, true] {
                        for act in [AdagnAct::None, AdagnAct::Gelu, AdagnAct::Silu] {
                            let mut spec = Spec::new()
                                .bool("VEC4", vec4)
                                .bool("HW_VEC4", hw_vec4)
                                .bool("CACHE", cache)
                                .flags(&["HAS_GAMMA", "HAS_BETA"], true)
                                .flags(&["HAS_FS", "HAS_FB"], has_film)
                                .u32("ACT", act.code())
                                .f16(f16);
                            if f16 {
                                spec = spec
                                    .flags(&["G_F16", "B_F16"], true)
                                    .flags(&["FS_F16", "FB_F16"], has_film);
                            }
                            let wgsl_p = crate::pipeline::portable_wgsl(&ADAGN_ACT, spec.clone());
                            assert!(
                                wgsl_p.contains("workgroupUniformLoad"),
                                "adagn_act portable missing uniform load"
                            );
                            if cache {
                                let wgsl_sg = crate::pipeline::render(&ADAGN_ACT, &spec.subgroups(true));
                                assert!(
                                    wgsl_sg.contains("subgroupAdd")
                                        && wgsl_sg.contains("workgroupUniformLoad")
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
