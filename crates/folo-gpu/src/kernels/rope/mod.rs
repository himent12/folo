//! Fused native `F32`/`F16` 2-D spatial RoPE (`rope2d`) and fused QKV split + optional per-head QK-RMSNorm +
//! optional 2-D spatial RoPE ([`qkv_qk_norm_rope2d_fwd`] / [`qkv_qk_norm_rope2d_bwd`]).

mod qkv;
mod qkv_shader;

pub use qkv::{QkvGradIn, QkvGradOut, QkvNormRopeConfig, qkv_qk_norm_rope2d_bwd, qkv_qk_norm_rope2d_fwd};

use super::layer_norm::{check_storage_buf, check_u32_span};
use super::{prod, vec_prelude, vec_prelude_f16};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

/// Optional 2-D spatial RoPE buffers and grid shape for fused QKV kernels.
pub struct Rope2dBufs<'a> {
    /// Y-axis cosine table `[grid_h, head_dim / 4]`.
    pub cos_h: &'a wgpu::Buffer,
    /// Y-axis sine table `[grid_h, head_dim / 4]`.
    pub sin_h: &'a wgpu::Buffer,
    /// X-axis cosine table `[grid_w, head_dim / 4]`.
    pub cos_w: &'a wgpu::Buffer,
    /// X-axis sine table `[grid_w, head_dim / 4]`.
    pub sin_w: &'a wgpu::Buffer,
    /// Spatial grid height (`grid_h * grid_w == n`).
    pub grid_h: usize,
    /// Spatial grid width (`grid_h * grid_w == n`).
    pub grid_w: usize,
    /// Element dtype (`F32` or `F16`) of all four trig tables.
    pub dtype: DType,
}

fn table_prelude(f16: bool, vec: bool) -> &'static str {
    match (f16, vec) {
        (false, true) => "alias TE = vec4<f32>;\nfn TV4(x: TE) -> vec4<f32> { return x; }\n",
        (false, false) => "alias TE = f32;\nfn TV4(x: TE) -> vec4<f32> { return vec4<f32>(x); }\n",
        (true, true) => "alias TE = vec4<f16>;\nfn TV4(x: TE) -> vec4<f32> { return vec4<f32>(x); }\n",
        (true, false) => "alias TE = f16;\nfn TV4(x: TE) -> vec4<f32> { return vec4<f32>(f32(x)); }\n",
    }
}

fn gen_rope2d(spec: &Spec) -> String {
    let vec = spec.get_bool("VEC4");
    let (x_f16, t_f16) = (spec.is_f16() && spec.get_bool("X_F16"), spec.is_f16() && spec.get_bool("T_F16"));
    let x_pre = if x_f16 { vec_prelude_f16(vec) } else { vec_prelude(vec) };
    format!("{x_pre}{}{}", table_prelude(t_f16, vec), include_str!("../../shaders/rope2d.wgsl"))
}

pub(super) fn scalar_read_ty(alias: &str, load: &str, f16: bool) -> String {
    let (ty, expr) = if f16 { ("f16", "f32(x)") } else { ("f32", "x") };
    format!("alias {alias} = {ty};\nfn {load}(x: {alias}) -> f32 {{ return {expr}; }}\n")
}

pub(super) fn scalar_x_prelude(f16: bool) -> &'static str {
    if f16 {
        "alias XE = f16;\nfn XL(x: XE) -> f32 { return f32(x); }\n\
         fn XOUT(x: f32) -> XE {\n\
           let b = bitcast<u32>(x); let a = b & 0x7fffffffu;\n\
           let inf = bitcast<f32>((b & 0x80000000u) | 0x7f800000u);\n\
           let fin = clamp(x, -65504.0, 65504.0);\n\
           return f16(select(select(fin, inf, a >= 0x477ff000u), x, a > 0x7f800000u));\n\
         }\n"
    } else {
        "alias XE = f32;\nfn XL(x: XE) -> f32 { return x; }\nfn XOUT(x: f32) -> XE { return x; }\n"
    }
}

pub(super) fn check_rope_bufs(
    ctx: &GpuContext,
    rope: &Rope2dBufs<'_>,
    n: usize,
    hd: usize,
    op: &'static str,
) -> Result<()> {
    check_dtype(ctx, rope.dtype, op)?;
    if hd < 4 || !hd.is_multiple_of(4) || rope.grid_h.checked_mul(rope.grid_w) != Some(n) {
        return Err(GpuError::Shape(format!(
            "{op}: invalid rope2d grid {}x{} for n={n}, hd={hd}",
            rope.grid_h, rope.grid_w
        )));
    }
    let q = hd / 4;
    let (he, we) = (prod(&[rope.grid_h, q])?, prod(&[rope.grid_w, q])?);
    for (b, elems) in [(rope.cos_h, he), (rope.sin_h, he), (rope.cos_w, we), (rope.sin_w, we)] {
        check_storage_buf(b, elems, rope.dtype, op)?;
    }
    check_u32_span(he, op)?;
    check_u32_span(we, op)
}

use Access::{Read as R, ReadWrite as RW};

static ROPE2D: KernelDef =
    KernelDef { name: "rope2d", storage: &[R, R, R, R, R, RW], source: Source::Generated(gen_rope2d) };

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[
    &ROPE2D,
    qkv_shader::QKV_DEFS[0],
    qkv_shader::QKV_DEFS[1],
    qkv_shader::QKV_DEFS[2],
    qkv_shader::QKV_DEFS[3],
    qkv_shader::QKV_DEFS[4],
    qkv_shader::QKV_DEFS[5],
    qkv_shader::QKV_DEFS[6],
    qkv_shader::QKV_DEFS[7],
];

/// Fused 2-D spatial RoPE over dense `x` (`[bh, h, w, 4 * q]`) with tables `cos_h`/`sin_h` (`[h, q]`) and
/// `cos_w`/`sin_w` (`[w, q]`), writing dense `y` (`[bh, h, w, 4 * q]`).
#[allow(clippy::too_many_arguments)]
pub fn rope2d(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    cos_h: &wgpu::Buffer,
    sin_h: &wgpu::Buffer,
    cos_w: &wgpu::Buffer,
    sin_w: &wgpu::Buffer,
    y: &wgpu::Buffer,
    bh: usize,
    h: usize,
    w: usize,
    q: usize,
    x_dtype: DType,
    table_dtype: DType,
    inverse: bool,
) -> Result<()> {
    let op = "rope2d";
    check_dtype(ctx, x_dtype, op)?;
    check_dtype(ctx, table_dtype, op)?;
    if ctx.caps().max_storage_buffers < 6 {
        return Err(GpuError::Limit(format!(
            "{op}: requires 6 storage buffers, adapter supports {}",
            ctx.caps().max_storage_buffers
        )));
    }
    let total_elems = prod(&[bh, h, w, prod(&[4, q])?])?;
    let (h_elems, w_elems) = (prod(&[h, q])?, prod(&[w, q])?);
    check_storage_buf(x, total_elems, x_dtype, op)?;
    check_storage_buf(cos_h, h_elems, table_dtype, op)?;
    check_storage_buf(sin_h, h_elems, table_dtype, op)?;
    check_storage_buf(cos_w, w_elems, table_dtype, op)?;
    check_storage_buf(sin_w, w_elems, table_dtype, op)?;
    check_storage_buf(y, total_elems, x_dtype, op)?;
    if total_elems == 0 {
        return Ok(());
    }
    let vec4 = q.is_multiple_of(4);
    let units_q = if vec4 { q / 4 } else { q };
    let total_units = prod(&[bh, h, w, units_q])?;
    check_u32_span(prod(&[total_units, 4])?, op)?;
    check_u32_span(prod(&[h, units_q])?, op)?;
    check_u32_span(prod(&[w, units_q])?, op)?;

    let (x_f16, t_f16) = (x_dtype == DType::F16, table_dtype == DType::F16);
    let spec = Spec::new().bool("VEC4", vec4).bool("X_F16", x_f16).bool("T_F16", t_f16).f16(x_f16 || t_f16);
    let k = ctx.kernel(&ROPE2D, spec)?;
    let p = Params::new().uz(total_units)?.uz(units_q)?.uz(h)?.uz(w)?.f(if inverse { -1.0 } else { 1.0 });
    ctx.dispatch(&k, &[x, cos_h, sin_h, cos_w, sin_w, y], &p, ctx.grid_1d(total_units as u64, 256)?)
}
