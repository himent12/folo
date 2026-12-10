//! Algebraically exact 4-quadrant `Upsample2x + Conv3x3` (forward, input grad, weight grad).
//!
//! - Forward: packs `[C_out, C_in, 3, 3]` into 4 quadrant `2×2` kernels `[4, C_out, C_in, 2, 2]` and runs a
//!   single batched `CONV_MODE=1, UP2X=true` implicit GEMM over coarse `[B, C_in, H, W]` (2.25× fewer MACs,
//!   direct scatter into `[B, C_out, 2*H, 2*W]`, Tensor-Core `coop_f16` + non-TC `gemm`, with split-K).
//! - Backward input (`dX`): packs `W` into `[C_in, C_out, 4, 4]` (`W_dx`) and runs a standard `4×4, stride=2,
//!   pad=1` conv over `dY [B, C_out, 2*H, 2*W]` -> `dX [B, C_in, H, W]` (2.25× fewer MACs, zero upsampled buffer).
//! - Backward weight (`dW`): computes the `4×4, stride=2, pad=1` cross-correlation `G4 [C_in, C_out, 4, 4]` in
//!   `F32` via `conv2d_backward_weight_as(dY, X)` (2.25× fewer MACs) and folds `4×4 -> 3×3` into `dW`.

use super::forward::ConvInput;
use super::{Conv2dDesc, conv2d, conv2d_backward_weight_as, split};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::elementwise::UnaryOp;
use crate::kernels::gemm::{BatchStrides, GemmBias, GemmDesc, check_dtype};
use crate::kernels::pooling::Window2d;
use crate::kernels::{check_buf, coop, prod};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

pub(super) static UP2X_PACK: KernelDef = KernelDef {
    name: "conv2d_up2x_pack",
    storage: &[Access::Read, Access::ReadWrite],
    source: Source::Static(
        "@group(0) @binding(1) var<storage, read> W: array<T>;\n\
         @group(0) @binding(2) var<storage, read_write> WQ: array<vec4<T>>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_index) lid: u32) {\n\
         \x20 let i = linear_id(wid, nwg, lid, 256u); let pairs = pu(0u); if (i >= pairs) { return; }\n\
         \x20 let b = i * 9u;\n\
         \x20 let w00 = f32(W[b]);      let w01 = f32(W[b + 1u]); let w02 = f32(W[b + 2u]);\n\
         \x20 let w10 = f32(W[b + 3u]); let w11 = f32(W[b + 4u]); let w12 = f32(W[b + 5u]);\n\
         \x20 let w20 = f32(W[b + 6u]); let w21 = f32(W[b + 7u]); let w22 = f32(W[b + 8u]);\n\
         \x20 WQ[i]               = vec4<T>(vec4<f32>(w00, w01 + w02, w10 + w20, (w11 + w12) + (w21 + w22)));\n\
         \x20 WQ[pairs + i]       = vec4<T>(vec4<f32>(w00 + w01, w02, (w10 + w11) + (w20 + w21), w12 + w22));\n\
         \x20 WQ[pairs * 2u + i]  = vec4<T>(vec4<f32>(w00 + w10, (w01 + w02) + (w11 + w12), w20, w21 + w22));\n\
         \x20 WQ[pairs * 3u + i]  = vec4<T>(vec4<f32>((w00 + w01) + (w10 + w11), w02 + w12, w20 + w21, w22));\n\
         }\n",
    ),
};

pub(super) static UP2X_DX_PACK: KernelDef = KernelDef {
    name: "conv2d_up2x_dx_pack",
    storage: &[Access::Read, Access::ReadWrite],
    source: Source::Static(
        "@group(0) @binding(1) var<storage, read> W: array<T>;\n\
         @group(0) @binding(2) var<storage, read_write> WDX: array<vec4<T>>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_index) lid: u32) {\n\
         \x20 let i = linear_id(wid, nwg, lid, 256u); let pairs = pu(0u); if (i >= pairs) { return; }\n\
         \x20 let cin = pu(1u); let cout = pu(2u); let co = i / cin; let ci = i - co * cin;\n\
         \x20 let b = i * 9u;\n\
         \x20 let w00 = f32(W[b]);      let w01 = f32(W[b + 1u]); let w02 = f32(W[b + 2u]);\n\
         \x20 let w10 = f32(W[b + 3u]); let w11 = f32(W[b + 4u]); let w12 = f32(W[b + 5u]);\n\
         \x20 let w20 = f32(W[b + 6u]); let w21 = f32(W[b + 7u]); let w22 = f32(W[b + 8u]);\n\
         \x20 let a0 = w10 + w20; let a1 = w11 + w21; let a2 = w12 + w22;\n\
         \x20 let b0 = w00 + w10; let b1 = w01 + w11; let b2 = w02 + w12;\n\
         \x20 let dst = (ci * cout + co) * 4u;\n\
         \x20 WDX[dst]      = vec4<T>(vec4<f32>(w22, w21 + w22, w20 + w21, w20));\n\
         \x20 WDX[dst + 1u] = vec4<T>(vec4<f32>(a2,  a1 + a2,   a0 + a1,   a0));\n\
         \x20 WDX[dst + 2u] = vec4<T>(vec4<f32>(b2,  b1 + b2,   b0 + b1,   b0));\n\
         \x20 WDX[dst + 3u] = vec4<T>(vec4<f32>(w02, w01 + w02, w00 + w01, w00));\n\
         }\n",
    ),
};

pub(super) static UP2X_DW_FOLD: KernelDef = KernelDef {
    name: "conv2d_up2x_dw_fold",
    storage: &[Access::Read, Access::ReadWrite],
    source: Source::Static(
        "@group(0) @binding(1) var<storage, read> G4: array<vec4<f32>>;\n\
         @group(0) @binding(2) var<storage, read_write> DW: array<T>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_index) lid: u32) {\n\
         \x20 let i = linear_id(wid, nwg, lid, 256u); let pairs = pu(0u); if (i >= pairs) { return; }\n\
         \x20 let cin = pu(1u); let cout = pu(2u); let co = i / cin; let ci = i - co * cin;\n\
         \x20 let src = (ci * cout + co) * 4u;\n\
         \x20 let g0 = G4[src]; let g1 = G4[src + 1u]; let g2 = G4[src + 2u]; let g3 = G4[src + 3u];\n\
         \x20 let s0 = g2 + g3; let s1 = g1 + g2; let s2 = g0 + g1;\n\
         \x20 let dst = i * 9u;\n\
         \x20 DW[dst]      = T(s0.z + s0.w); DW[dst + 1u] = T(s0.y + s0.z); DW[dst + 2u] = T(s0.x + s0.y);\n\
         \x20 DW[dst + 3u] = T(s1.z + s1.w); DW[dst + 4u] = T(s1.y + s1.z); DW[dst + 5u] = T(s1.x + s1.y);\n\
         \x20 DW[dst + 6u] = T(s2.z + s2.w); DW[dst + 7u] = T(s2.y + s2.z); DW[dst + 8u] = T(s2.x + s2.y);\n\
         }\n",
    ),
};

/// Problem dimensions of an algebraically exact `Upsample2x + Conv3x3` (`stride=1, pad=1, dilation=1, groups=1`).
#[derive(Clone, Copy, Debug)]
pub struct Up2xDesc {
    /// Batch size.
    pub n: usize,
    /// Input channels.
    pub c_in: usize,
    /// Coarse input height (output height is `2 * h`).
    pub h: usize,
    /// Coarse input width (output width is `2 * w`).
    pub w: usize,
    /// Output channels.
    pub c_out: usize,
    /// Storage type of input, weight, bias, and output (accumulation is `f32`).
    pub dtype: DType,
}

/// Forward `Conv3x3(Upsample2x(x), weight, bias)` via 4-quadrant `2×2` implicit GEMM.
pub fn conv2d_up2x(
    ctx: &GpuContext,
    u: Up2xDesc,
    (x, at): (&wgpu::Buffer, ConvInput),
    weight: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
) -> Result<()> {
    check_dtype(ctx, u.dtype, "conv2d_up2x")?;
    let oh2 = u.h.checked_mul(2).ok_or_else(|| shape_err("conv2d_up2x: 2*H overflows"))?;
    let ow2 = u.w.checked_mul(2).ok_or_else(|| shape_err("conv2d_up2x: 2*W overflows"))?;
    let out_elems = prod(&[u.n, u.c_out, oh2, ow2])?;
    let image = prod(&[u.c_in, u.h, u.w])?;
    if u.n > 1 && at.n_stride < image {
        return Err(shape_err(format!("conv2d_up2x: images {} apart overlap ({image})", at.n_stride)));
    }
    let last_x = match u.n.checked_sub(1) {
        Some(last_img) if image > 0 => last_img
            .checked_mul(at.n_stride)
            .and_then(|v| v.checked_add(at.offset)?.checked_add(image))
            .ok_or_else(|| shape_err("conv2d_up2x: input extent overflows"))?,
        _ => 0,
    };
    check_buf(x, last_x, u.dtype, "conv2d_up2x input")?;
    check_buf(weight, prod(&[u.c_out, u.c_in, 9])?, u.dtype, "conv2d_up2x weight")?;
    if let Some(b) = bias {
        check_buf(b, u.c_out, u.dtype, "conv2d_up2x bias")?;
    }
    check_buf(y, out_elems, u.dtype, "conv2d_up2x output")?;
    if out_elems == 0 {
        return Ok(());
    }
    if u.c_in == 0 && bias.is_none() {
        ctx.clear(y, u.dtype.bytes(out_elems));
        return Ok(());
    }
    if u.n.saturating_mul(4) > 65_535 {
        return Err(GpuError::Limit("conv2d_up2x: batch * 4 exceeds 65535".into()));
    }
    let pairs = prod(&[u.c_out, u.c_in])?;
    let wq = if pairs > 0 {
        let wq_elems = prod(&[4, pairs, 4])?;
        let buf = ctx.alloc(u.dtype.bytes(wq_elems))?;
        let pack_k = ctx.kernel(&UP2X_PACK, Spec::new().f16(u.dtype == DType::F16))?;
        ctx.dispatch(
            &pack_k,
            &[weight, buf.raw()],
            &Params::new().uz(pairs)?,
            ctx.grid_1d(pairs as u64, 256)?,
        )?;
        Some(buf)
    } else {
        None
    };
    let wq_raw = wq.as_ref().map_or(ctx.dummy(), |b| b.raw());

    let hw = prod(&[u.h, u.w])?;
    let k_dim = prod(&[u.c_in, 4])?;
    let d = Conv2dDesc {
        n: u.n,
        c_in: u.c_in,
        h: u.h,
        w: u.w,
        c_out: u.c_out,
        groups: 1,
        win: Window2d { kernel: (2, 2), stride: (1, 1), padding: (0, 0), dilation: (1, 1) },
        act: UnaryOp::Identity,
        dtype: u.dtype,
    };
    let mut g = GemmDesc::new(u.c_out, hw, k_dim, false, false, u.n);
    g.batch = (u.n, 4);
    g.lda = k_dim;
    g.ldb = hw;
    g.ldc = 4 * hw;
    g.a = BatchStrides { offset: 0, outer: 0, inner: u.c_out * k_dim };
    g.b = BatchStrides { offset: at.offset, outer: at.n_stride, inner: 0 };
    g.c = BatchStrides { offset: 0, outer: u.c_out * 4 * hw, inner: 0 };
    g.bias_strides = BatchStrides { offset: 0, outer: 0, inner: 0 };
    g.bias = if bias.is_some() { GemmBias::Row } else { GemmBias::None };
    g.act = UnaryOp::Identity;
    g.dtype = u.dtype;

    if u.dtype == DType::F16
        && ctx.tensor_cores()
        && g.k > 0
        && coop::encode_conv_up2x(ctx, &d, &g, (u.h, u.w), x, wq_raw, bias.unwrap_or(ctx.dummy()), y)?
    {
        return Ok(());
    }
    split::dispatch_gemm_conv(
        ctx,
        &d,
        (&g, &g),
        (u.h, u.w),
        (wq_raw, x, bias, y, split::ConvExtra::Up2x { h: u.h, w: u.w }),
        (1, None, None, g.k > 0),
    )
}

/// Input gradient of [`conv2d_up2x`]: exact `4×4, stride=2, pad=1` conv from `grad [B, C_out, 2*H, 2*W]` to
/// coarse `gx [B, C_in, H, W]` (2.25× fewer MACs, zero upsampled buffer).
pub fn conv2d_up2x_backward_input(
    ctx: &GpuContext,
    u: Up2xDesc,
    grad: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    gx: &wgpu::Buffer,
) -> Result<()> {
    check_dtype(ctx, u.dtype, "conv2d_up2x_backward_input")?;
    let oh2 = u.h.checked_mul(2).ok_or_else(|| shape_err("conv2d_up2x_backward_input: 2*H overflows"))?;
    let ow2 = u.w.checked_mul(2).ok_or_else(|| shape_err("conv2d_up2x_backward_input: 2*W overflows"))?;
    let total_x = prod(&[u.n, u.c_in, u.h, u.w])?;
    check_buf(grad, prod(&[u.n, u.c_out, oh2, ow2])?, u.dtype, "conv2d_up2x_backward_input grad")?;
    check_buf(weight, prod(&[u.c_out, u.c_in, 9])?, u.dtype, "conv2d_up2x_backward_input weight")?;
    check_buf(gx, total_x, u.dtype, "conv2d_up2x_backward_input output")?;
    if total_x == 0 {
        return Ok(());
    }
    if u.c_out == 0 {
        ctx.clear(gx, u.dtype.bytes(total_x));
        return Ok(());
    }
    let pairs = prod(&[u.c_out, u.c_in])?;
    let wdx = ctx.alloc(u.dtype.bytes(prod(&[pairs, 16])?))?;
    let pack_k = ctx.kernel(&UP2X_DX_PACK, Spec::new().f16(u.dtype == DType::F16))?;
    ctx.dispatch(
        &pack_k,
        &[weight, wdx.raw()],
        &Params::new().uz(pairs)?.uz(u.c_in)?.uz(u.c_out)?,
        ctx.grid_1d(pairs as u64, 256)?,
    )?;
    let d4 = Conv2dDesc {
        n: u.n,
        c_in: u.c_out,
        h: oh2,
        w: ow2,
        c_out: u.c_in,
        groups: 1,
        win: Window2d::square(4, 2, 1),
        act: UnaryOp::Identity,
        dtype: u.dtype,
    };
    conv2d(ctx, &d4, grad, wdx.raw(), None, gx).map(drop)
}

/// Weight gradient of [`conv2d_up2x`]: exact `4×4, stride=2, pad=1` weight-grad cross-correlation in F32
/// folded into `gw [C_out, C_in, 3, 3]` as `out` (`F32` or `u.dtype`).
pub fn conv2d_up2x_backward_weight_as(
    ctx: &GpuContext,
    u: Up2xDesc,
    x: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    gw: &wgpu::Buffer,
    out: DType,
) -> Result<()> {
    check_dtype(ctx, u.dtype, "conv2d_up2x_backward_weight")?;
    if out != DType::F32 && out != u.dtype {
        return Err(GpuError::DType { op: "conv2d_up2x_backward_weight output", dtype: out });
    }
    let oh2 = u.h.checked_mul(2).ok_or_else(|| shape_err("conv2d_up2x_backward_weight: 2*H overflows"))?;
    let ow2 = u.w.checked_mul(2).ok_or_else(|| shape_err("conv2d_up2x_backward_weight: 2*W overflows"))?;
    let wn = prod(&[u.c_out, u.c_in, 9])?;
    check_buf(x, prod(&[u.n, u.c_in, u.h, u.w])?, u.dtype, "conv2d_up2x_backward_weight input")?;
    check_buf(grad, prod(&[u.n, u.c_out, oh2, ow2])?, u.dtype, "conv2d_up2x_backward_weight grad")?;
    check_buf(gw, wn, out, "conv2d_up2x_backward_weight output")?;
    if wn == 0 {
        return Ok(());
    }
    if u.n * u.h * u.w == 0 {
        ctx.clear(gw, out.bytes(wn));
        return Ok(());
    }
    let pairs = prod(&[u.c_out, u.c_in])?;
    let g4 = ctx.alloc(DType::F32.bytes(prod(&[pairs, 16])?))?;
    let d4 = Conv2dDesc {
        n: u.n,
        c_in: u.c_out,
        h: oh2,
        w: ow2,
        c_out: u.c_in,
        groups: 1,
        win: Window2d::square(4, 2, 1),
        act: UnaryOp::Identity,
        dtype: u.dtype,
    };
    conv2d_backward_weight_as(ctx, &d4, grad, x, g4.raw(), DType::F32)?;
    let fold_k = ctx.kernel(&UP2X_DW_FOLD, Spec::new().f16(out == DType::F16))?;
    ctx.dispatch(
        &fold_k,
        &[g4.raw(), gw],
        &Params::new().uz(pairs)?.uz(u.c_in)?.uz(u.c_out)?,
        ctx.grid_1d(pairs as u64, 256)?,
    )
}
