//! Single-dispatch, WebGPU-portable fused `QK-RMSNorm + 2-D spatial RoPE` kernel (`qk_rmsnorm_rope2d`)
//! over dense `[B, H, T, D]` (`T = grid_h * grid_w`, `D >= 4` divisible by 4).
//!
//! Matches `folo_nn::RmsNorm` followed by `folo_nn::RoPE2d`:
//! - RMS-normalizes every head vector `[D]` in `F32` (`x_norm[d] = x[d] / sqrt(mean(x^2) + eps) * weight[d]`,
//!   with `weight` optional).
//! - Applies 2-D spatial rotary rotations in registers before a single global store: Y-axis rotation on
//!   channels `[0..D/2]` pairing `(j, j + D/4)` with `(cos_h[yi, j], sin_h[yi, j])`, and X-axis rotation on
//!   channels `[D/2..D]` pairing `(D/2 + j, 3*D/4 + j)` with `(cos_w[xi, j], sin_w[xi, j])`.
//! - Uses 7 storage buffer bindings (within the 8-buffer WebGPU baseline) and zero subgroup instructions
//!   (100% WebGPU/wasm32 portable). Packs multiple head vectors per 256-thread workgroup (`GRP` in
//!   `{8, 16, 32, 64}`) with register caching up to `D <= 256`, and falls back to `GRP = 256` streaming for
//!   larger `D`.

use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::kernels::layer_norm::{check_eps, check_storage_buf, check_u32_span};
use crate::kernels::{check_storage_slots, emit_binds, prod, scalar_io};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

/// Allowed per-row reduction group widths for [`QK_RMSNORM_ROPE2D`].
pub(crate) const ALLOWED_GRPS: [u32; 5] = [8, 16, 32, 64, 256];

/// Shape, precision, and stability parameters for [`qk_rmsnorm_rope2d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QkRmsNormRope2dConfig {
    /// Batch size `B`.
    pub batch: usize,
    /// Attention head count `H`.
    pub heads: usize,
    /// Spatial grid height `grid_h` (`T = grid_h * grid_w`).
    pub grid_h: usize,
    /// Spatial grid width `grid_w` (`T = grid_h * grid_w`).
    pub grid_w: usize,
    /// Per-head feature dimension `D` (`>= 4` and divisible by 4).
    pub head_dim: usize,
    /// RMSNorm epsilon (`>= 0.0`, finite).
    pub eps: f32,
    /// Storage dtype of `x` and `y` (`F32` or `F16`).
    pub x_dtype: DType,
    /// Storage dtype of optional `weight` (`F32` or `F16`; ignored when `weight` is `None`).
    pub w_dtype: DType,
    /// Storage dtype of `(cos_h, sin_h, cos_w, sin_w)` (`F32` or `F16`).
    pub table_dtype: DType,
}

use Access::{Read as R, ReadWrite as RW};

pub(super) static QK_RMSNORM_ROPE2D: KernelDef = KernelDef {
    name: "qk_rmsnorm_rope2d",
    storage: &[R, R, R, R, R, R, RW],
    source: Source::Generated(gen_qk_rmsnorm_rope2d),
};

fn gen_qk_rmsnorm_rope2d(spec: &Spec) -> String {
    let half = spec.is_f16();
    let x_f16 = half && spec.get_bool("X_F16");
    let w_f16 = half && spec.get_bool("W_F16");
    let t_f16 = half && spec.get_bool("T_F16");
    format!(
        "{}{}{}{}{}",
        scalar_io("XE", "XL", Some("XS"), x_f16),
        scalar_io("WE", "WL", None, w_f16),
        scalar_io("TE", "TL", None, t_f16),
        emit_binds(
            &[("X", "XE"), ("W", "WE"), ("COS_H", "TE"), ("SIN_H", "TE"), ("COS_W", "TE"), ("SIN_W", "TE"),],
            &[("Y", "XE")],
        ),
        include_str!("../../shaders/qk_rmsnorm_rope2d.wgsl"),
    )
}

/// Selects `(grp, cache)` for `head_dim` (`<= 256` fits 2 pairs/thread in registers).
fn select_grp(head_dim: usize) -> (u32, bool) {
    if head_dim <= 32 {
        (8, true)
    } else if head_dim <= 64 {
        (16, true)
    } else if head_dim <= 128 {
        (32, true)
    } else if head_dim <= 256 {
        (64, true)
    } else {
        (256, false)
    }
}

/// Single-dispatch fused `QK-RMSNorm + 2-D spatial RoPE` over dense `[B, H, grid_h * grid_w, D]`.
///
/// Writes dense `y` of the same shape and dtype as `x`. `cos_h`/`sin_h` must hold at least
/// `grid_h * (D / 4)` elements and `cos_w`/`sin_w` at least `grid_w * (D / 4)` elements (so both exact
/// `[grid_h, D/4]` slices and full `[max_h, D/4]` `RoPE2d` buffers work directly).
#[allow(clippy::too_many_arguments)]
pub fn qk_rmsnorm_rope2d(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    weight: Option<&wgpu::Buffer>,
    cos_h: &wgpu::Buffer,
    sin_h: &wgpu::Buffer,
    cos_w: &wgpu::Buffer,
    sin_w: &wgpu::Buffer,
    y: &wgpu::Buffer,
    cfg: QkRmsNormRope2dConfig,
) -> Result<()> {
    const OP: &str = "qk_rmsnorm_rope2d";
    check_dtype(ctx, cfg.x_dtype, OP)?;
    if weight.is_some() {
        check_dtype(ctx, cfg.w_dtype, OP)?;
    }
    check_dtype(ctx, cfg.table_dtype, OP)?;
    check_eps(cfg.eps, OP)?;
    check_storage_slots(ctx, 7, OP)?;
    if cfg.head_dim < 4 || !cfg.head_dim.is_multiple_of(4) {
        return Err(GpuError::Shape(format!(
            "{OP}: head_dim must be >= 4 and divisible by 4, got {}",
            cfg.head_dim
        )));
    }
    let q = cfg.head_dim / 4;
    let t_len = prod(&[cfg.grid_h, cfg.grid_w])?;
    let total_rows = prod(&[cfg.batch, cfg.heads, t_len])?;
    let total_elems = prod(&[total_rows, cfg.head_dim])?;
    let h_elems = prod(&[cfg.grid_h, q])?;
    let w_elems = prod(&[cfg.grid_w, q])?;
    check_storage_buf(x, total_elems, cfg.x_dtype, OP)?;
    check_storage_buf(y, total_elems, cfg.x_dtype, OP)?;
    if let Some(w) = weight {
        check_storage_buf(w, cfg.head_dim, cfg.w_dtype, OP)?;
    }
    check_storage_buf(cos_h, h_elems, cfg.table_dtype, OP)?;
    check_storage_buf(sin_h, h_elems, cfg.table_dtype, OP)?;
    check_storage_buf(cos_w, w_elems, cfg.table_dtype, OP)?;
    check_storage_buf(sin_w, w_elems, cfg.table_dtype, OP)?;
    if total_elems == 0 {
        return Ok(());
    }
    check_u32_span(total_elems, OP)?;
    check_u32_span(total_rows, OP)?;
    check_u32_span(h_elems, OP)?;
    check_u32_span(w_elems, OP)?;

    let (grp, cache) = select_grp(cfg.head_dim);
    let items_per_wg = (256 / grp) as usize;
    let workgroups = total_rows.div_ceil(items_per_wg);
    let x_f16 = cfg.x_dtype == DType::F16;
    let w_f16 = weight.is_some() && cfg.w_dtype == DType::F16;
    let t_f16 = cfg.table_dtype == DType::F16;

    let mut spec = Spec::new()
        .u32("GRP", grp)
        .bool("CACHE", cache)
        .bool("HAS_W", weight.is_some())
        .f16(x_f16 || w_f16 || t_f16);
    if x_f16 {
        spec = spec.bool("X_F16", true);
    }
    if w_f16 {
        spec = spec.bool("W_F16", true);
    }
    if t_f16 {
        spec = spec.bool("T_F16", true);
    }

    let k = ctx.kernel(&QK_RMSNORM_ROPE2D, spec)?;
    let p = Params::new()
        .uz(total_rows)?
        .uz(cfg.grid_h)?
        .uz(cfg.grid_w)?
        .uz(q)?
        .f((1.0 / cfg.head_dim as f64) as f32)
        .f(cfg.eps)
        .f(cfg.eps.sqrt());
    let w_buf = weight.unwrap_or_else(|| ctx.dummy());
    ctx.dispatch(
        &k,
        &[x, w_buf, cos_h, sin_h, cos_w, sin_w, y],
        &p,
        ctx.grid_1d(workgroups as u64 * 256, 256)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qk_rmsnorm_rope2d_wgsl_is_portable_without_subgroups() {
        for &grp in &ALLOWED_GRPS {
            let cache = grp != 256;
            for &f16 in &[false, true] {
                for &has_w in &[false, true] {
                    let mut spec =
                        Spec::new().u32("GRP", grp).bool("CACHE", cache).bool("HAS_W", has_w).f16(f16);
                    if f16 {
                        spec = spec.bool("X_F16", true).bool("W_F16", has_w).bool("T_F16", true);
                    }
                    let wgsl = crate::pipeline::render(&QK_RMSNORM_ROPE2D, &spec);
                    assert!(
                        !wgsl.contains("subgroup"),
                        "qk_rmsnorm_rope2d emitted subgroup token for {}:\n{wgsl}",
                        spec.describe()
                    );
                    assert!(
                        wgsl.contains("workgroupUniformLoad"),
                        "qk_rmsnorm_rope2d must guard cold scale path with workgroupUniformLoad"
                    );
                }
            }
        }
    }
}
