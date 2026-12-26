//! The forward conv at listed output pixels ([`conv2d_sites`]): `CONV_MODE` 1 with `SITES`, bit-for-bit identical
//! to the dense conv at each listed pixel.

use std::fmt::Write as _;

use super::{Conv2dDesc, ConvInput, split};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::gemm::{BatchStrides, check_dtype};
use crate::kernels::{check_buf, coop, prod};

pub(crate) const SITES_BINDING: &str = "@group(0) @binding(5) var<storage, read> SITE_LIST: array<u32>;\n";
pub(crate) const SITES_LIVE: &str = "  let soff = b1 * (N + 1u); let live = min(SITE_LIST[soff], N);\n";

pub(crate) fn forward_column(inner: &str, sites: bool) -> String {
    let pixel = if sites {
        format!(
            "  let cj = n0 + {inner}; let cjok = cj < live;\n\
             \x20 let cpx = SITE_LIST[soff + 1u + select(0u, cj, cjok)];\n\
             \x20 let coh = cpx / OW; let cow = cpx % OW;\n"
        )
    } else {
        format!("  let cj = n0 + {inner}; let cjok = cj < N;\n  let coh = cj / OW; let cow = cj % OW;\n")
    };
    pixel + "  let cih0 = i32(coh * SH) - PH; let ciw0 = i32(cow * SW) - PW;\n"
}

/// Shared tap-mask setup emitter for forward, stride-1 dX, and stride-phase dX windows (`<= 32` taps).
#[allow(clippy::too_many_arguments)]
pub(crate) fn tap_mask_setup(
    kh_n: u32,
    kw_n: u32,
    dh_n: u32,
    dw_n: u32,
    coords: (&str, &str, &str, &str, &str),
    base_var: &str,
    extra_consts: &str,
) -> String {
    tap_mask_setup_with(kh_n, kw_n, dh_n, dw_n, coords, base_var, "offB + ", extra_consts)
}

/// [`tap_mask_setup`] with a configurable `base_prefix` (empty for `CAT > 1` where `cat_b` adds per-part offsets).
#[allow(clippy::too_many_arguments)]
pub(crate) fn tap_mask_setup_with(
    kh_n: u32,
    kw_n: u32,
    dh_n: u32,
    dw_n: u32,
    (h_var, w_var, sign, h_lim, w_lim): (&str, &str, &str, &str, &str),
    base_var: &str,
    base_prefix: &str,
    extra_consts: &str,
) -> String {
    let mut s = String::from("  var vm = 0u;\n  if (cjok) {\n");
    for kh in 0..kh_n {
        for kw in 0..kw_n {
            let _ = writeln!(
                s,
                "    if (u32({h_var} {sign} {}i) < {h_lim} && u32({w_var} {sign} {}i) < {w_lim}) {{ vm |= {}u; }}",
                kh * dh_n,
                kw * dw_n,
                1u32 << (kh * kw_n + kw)
            );
        }
    }
    let _ = writeln!(
        s,
        "  }}\n  let {base_var} = {base_prefix}bitcast<u32>({h_var} * i32({w_lim}) + {w_var});\n  {extra_consts}"
    );
    s
}

/// Shared tap-masked B-tile load emitter for forward, stride-1 dX, and stride-phase dX.
pub(crate) fn tap_mask_load(
    (buf, base, dst, cast, zero, o): (&str, &str, &str, &str, &str, &str),
    (taps_expr, addr_expr): (&str, &str),
    check: bool,
) -> String {
    let kcheck = if check { "k < K && " } else { "" };
    format!(
        "    {{ let k = k0 + {o}; let ch = k / ({taps_expr}); let r = k - ch * ({taps_expr});\n\
         \x20     if ({kcheck}((vm >> r) & 1u) != 0u) {{ {dst} = {cast}({buf}[{base} + {addr_expr}]); }} else {{ {dst} = {zero}; }} }}\n"
    )
}

/// `y = act(conv2d(x, weight) + bias)` at listed output pixels (`sites` u32 `[N, 1 + cap]`, `y` `[N, C_out, cap]`).
#[allow(clippy::too_many_arguments)]
pub fn conv2d_sites(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    (x, at): (&wgpu::Buffer, ConvInput),
    weight: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    sites: &wgpu::Buffer,
    cap: usize,
    y: &wgpu::Buffer,
) -> Result<()> {
    check_dtype(ctx, d.dtype, "conv2d_sites")?;
    if d.groups != 1 || d.n > 65535 {
        return Err(shape_err("conv2d_sites: grouped convs and batches over 65535 images are not supported"));
    }
    let (oh, ow) = d.check_operands((x, at.offset, at.n_stride), weight, bias, d.dtype)?;
    check_buf(sites, prod(&[d.n, cap + 1])?, DType::F32, "conv2d_sites sites")?;
    let out_elems = prod(&[d.n, d.c_out, cap])?;
    check_buf(y, out_elems, d.dtype, "conv2d_sites output")?;
    if out_elems == 0 || oh * ow == 0 {
        return Ok(());
    }
    let mut dense = d.gemm_view(oh, ow, bias.is_some());
    dense.b.offset = at.offset;
    dense.b.outer = at.n_stride;
    let mut g = dense.clone();
    g.n = cap;
    g.ldc = cap;
    g.c = BatchStrides { offset: 0, outer: d.c_out * cap, inner: d.c_out * cap };

    if d.dtype == DType::F16 && ctx.tensor_cores() {
        if d.is_pointwise() {
            return Err(GpuError::Unsupported("conv2d_sites: a 1x1 conv on tensor cores"));
        }
        if coop::encode_conv_split(
            ctx,
            d,
            (&dense, &g),
            (oh, ow),
            (weight, x, bias, y, split::ConvExtra::Sites(sites)),
            (1, d.n * d.groups, DType::F16, None, None),
        )? {
            return Ok(());
        }
    }

    split::dispatch_gemm_conv(
        ctx,
        d,
        (&dense, &g),
        (oh, ow),
        (weight, x, bias, y, split::ConvExtra::Sites(sites)),
        (1, None, None, !d.is_pointwise()),
    )
}
