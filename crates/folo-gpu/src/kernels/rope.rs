//! Fused native `F32`/`F16` 2-D spatial rotary positional embedding kernel (`rope2d.wgsl`).
//!
//! Rotates `[B * H, h, w, 4 * q]` in one dispatch (forward with `sign = +1.0`, backward with `sign = -1.0`),
//! performing all trig arithmetic in `F32` registers while supporting `F32` or `F16` activations and `F32` or
//! `F16` precomputed `cos`/`sin` tables independently.

use super::layer_norm::{check_storage_buf, check_u32_span};
use super::{prod, vec_prelude, vec_prelude_f16};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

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
    let x_f16 = spec.is_f16() && spec.get_bool("X_F16");
    let t_f16 = spec.is_f16() && spec.get_bool("T_F16");
    let x_pre = if x_f16 { vec_prelude_f16(vec) } else { vec_prelude(vec) };
    let t_pre = table_prelude(t_f16, vec);
    format!("{x_pre}{t_pre}{}", include_str!("../shaders/rope2d.wgsl"))
}

use Access::{Read as R, ReadWrite as RW};

static ROPE2D: KernelDef =
    KernelDef { name: "rope2d", storage: &[R, R, R, R, R, RW], source: Source::Generated(gen_rope2d) };

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&ROPE2D];

/// Fused 2-D spatial RoPE over dense `x` (`[bh, h, w, 4 * q]`) with tables `cos_h`/`sin_h` (`[h, q]`) and
/// `cos_w`/`sin_w` (`[w, q]`), writing dense `y` (`[bh, h, w, 4 * q]`).
///
/// `inverse == false` computes forward rotation; `inverse == true` computes the exact adjoint (`-sin`).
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
    let d = prod(&[4, q])?;
    let total_elems = prod(&[bh, h, w, d])?;
    let h_elems = prod(&[h, q])?;
    let w_elems = prod(&[w, q])?;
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
    let sign = if inverse { -1.0f32 } else { 1.0f32 };
    let p = Params::new().uz(total_units)?.uz(units_q)?.uz(h)?.uz(w)?.f(sign);
    ctx.dispatch(&k, &[x, cos_h, sin_h, cos_w, sin_w, y], &p, ctx.grid_1d(total_units as u64, 256)?)
}
