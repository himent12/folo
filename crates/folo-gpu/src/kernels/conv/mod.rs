//! 2-D convolution, NCHW, with stride, padding, dilation, groups and fused bias + activation, plus input and
//! weight gradients.

mod depthwise;
mod dw_rows;
mod forward;
mod halo;
mod halo_up2x;
mod input_grad;
mod sites;
pub(crate) mod split;
mod up2x;
mod weight_grad;

pub use forward::{
    ConvInput, ConvPart, ConvPlan, conv2d, conv2d_cat, conv2d_input, conv2d_input_add, conv2d_with_config,
    conv2d_with_plan,
};
pub use input_grad::conv2d_backward_input;
pub(crate) use input_grad::{
    PHASE_PIXEL, Phase, subpixel_epilogue_coop, subpixel_epilogue_gemm, subpixel_spec_params,
};
pub use sites::conv2d_sites;
pub(crate) use sites::{
    SITES_BINDING, SITES_LIVE, forward_column, tap_mask_load, tap_mask_setup, tap_mask_setup_with,
};
pub use up2x::{Up2xDesc, conv2d_up2x, conv2d_up2x_backward_input, conv2d_up2x_backward_weight_as};
#[cfg(test)]
pub(crate) use weight_grad::{LAST_ROUTE, WgradRoute, finish_wgrad};
pub(crate) use weight_grad::{
    WgradPlan, can_pointwise_wgrad, plan_wgrad_launch, weight_grad_dims, wgrad_b_load, wgrad_b_setup,
    wgrad_b_units, wgrad_dispatch_and_finish,
};
pub use weight_grad::{conv2d_backward_weight, conv2d_backward_weight_as};

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&crate::pipeline::KernelDef] = &[
    &depthwise::DEPTHWISE,
    &depthwise::DEPTHWISE_GRAD,
    &halo::HALO,
    &halo::HALO_RES,
    &halo::HALO_OUT3,
    &halo::HALO_OUT3_TANH,
    &halo::HALO_SILU,
    &halo::HALO_SILU_RES,
    &halo_up2x::HALO_UP2X,
    &input_grad::PHASE_PACK,
    &input_grad::SUBPIXEL_PACK,
    &split::SPLIT_FINISH,
    &split::SPLIT_FINISH_RES,
    &split::UP2X_SPLIT_FINISH,
    &up2x::UP2X_PACK,
    &up2x::UP2X_DX_PACK,
    &up2x::UP2X_DW_FOLD,
    &weight_grad::WGRAD_REDUCE,
];

pub(crate) fn depthwise_fits(spec: &Spec) -> bool {
    depthwise::forward_fits(spec)
}

pub(crate) fn depthwise_grad_fits(spec: &Spec) -> bool {
    depthwise::grad_fits(spec, weight_grad::MAX_DEPTHWISE_TAPS)
}

pub(crate) fn split_fits(spec: &Spec) -> bool {
    split::finish_fits(spec)
}

pub(crate) fn halo_silu_fits(spec: &Spec) -> bool {
    matches!(spec.get("MODE"), Some(crate::pipeline::SpecVal::U32(m)) if m <= halo::MAX_SILU_MODE)
}

use super::{check_buf, prod};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{Result, shape_err};
use crate::kernels::elementwise::UnaryOp;
use crate::kernels::gemm::{BatchStrides, GemmBias, GemmDesc, check_dtype};
use crate::kernels::pooling::Window2d;
use crate::pipeline::Spec;

/// A conv2d problem.
#[derive(Clone, Debug)]
pub struct Conv2dDesc {
    /// Batch size.
    pub n: usize,
    /// Input channels.
    pub c_in: usize,
    /// Input height.
    pub h: usize,
    /// Input width.
    pub w: usize,
    /// Output channels.
    pub c_out: usize,
    /// Channel groups.
    pub groups: usize,
    /// Kernel, stride, padding, dilation.
    pub win: Window2d,
    /// Activation applied after the bias.
    pub act: UnaryOp,
    /// Storage type of input, weight, bias and output (accumulation is f32).
    pub dtype: DType,
}

impl Conv2dDesc {
    /// Output `(OH, OW)`.
    pub fn output(&self) -> Result<(usize, usize)> {
        self.win.output(self.h, self.w)
    }

    /// Multiply-accumulates ×2.
    pub fn flops(&self) -> Result<f64> {
        let (oh, ow) = self.output()?;
        Ok(2.0
            * (self.n * self.c_out * oh * ow) as f64
            * (self.c_in / self.groups.max(1) * self.win.kernel.0 * self.win.kernel.1) as f64)
    }

    fn validate(&self) -> Result<()> {
        shape_error_if!(
            self.groups == 0
                || !self.c_in.is_multiple_of(self.groups)
                || !self.c_out.is_multiple_of(self.groups),
            format!("conv2d: groups {} must divide C_in {} and C_out {}", self.groups, self.c_in, self.c_out)
        );
        self.win.check_limits()
    }

    /// Validates strided input, weight, bias, and output buffers and returns `(OH, OW)`.
    pub(crate) fn check_input_buffers(
        &self,
        input: (&wgpu::Buffer, usize, usize),
        weight: &wgpu::Buffer,
        bias: Option<&wgpu::Buffer>,
        y: &wgpu::Buffer,
    ) -> Result<(usize, usize)> {
        let (oh, ow) = self.check_operands(input, weight, bias, self.dtype)?;
        check_buf(y, prod(&[self.n, self.c_out, oh, ow])?, self.dtype, "conv2d output")?;
        Ok((oh, ow))
    }

    /// Validates strided input, weight, and optional bias (`bias_dt`) buffers and returns `(OH, OW)`.
    pub(crate) fn check_operands(
        &self,
        (x, offset, n_stride): (&wgpu::Buffer, usize, usize),
        weight: &wgpu::Buffer,
        bias: Option<&wgpu::Buffer>,
        bias_dt: DType,
    ) -> Result<(usize, usize)> {
        self.validate()?;
        let (oh, ow) = self.output()?;
        let (kh, kw) = self.win.kernel;
        check_strided_input(
            ("conv2d", "conv2d input"),
            x,
            self.n,
            prod(&[self.c_in, self.h, self.w])?,
            offset,
            n_stride,
            self.dtype,
        )?;
        check_buf(
            weight,
            prod(&[self.c_out, self.c_in / self.groups, kh, kw])?,
            self.dtype,
            "conv2d weight",
        )?;
        if let Some(b) = bias {
            check_buf(b, self.c_out, bias_dt, "conv2d bias")?;
        }
        Ok((oh, ow))
    }

    /// Checks dense operand buffers (input/weight as `self.dtype`; output/bias as `out`) and returns `(OH, OW)`.
    pub(crate) fn check_buffers(
        &self,
        x: &wgpu::Buffer,
        weight: &wgpu::Buffer,
        bias: Option<&wgpu::Buffer>,
        y: &wgpu::Buffer,
        out: DType,
    ) -> Result<(usize, usize)> {
        let (oh, ow) = self.check_operands((x, 0, prod(&[self.c_in, self.h, self.w])?), weight, bias, out)?;
        check_buf(y, prod(&[self.n, self.c_out, oh, ow])?, out, "conv2d output")?;
        Ok((oh, ow))
    }

    /// Forward conv as a batched GEMM over `(image, group)`.
    pub(crate) fn gemm_view(&self, oh: usize, ow: usize, bias: bool) -> GemmDesc {
        let (kh, kw) = self.win.kernel;
        let (cin_g, cout_g) = (self.c_in / self.groups, self.c_out / self.groups);
        let (k_dim, hw_in, hw_out) = (cin_g * kh * kw, self.h * self.w, oh * ow);
        let mut g = GemmDesc::new(cout_g, hw_out, k_dim, false, false, self.n);
        g.batch = (self.n, self.groups);
        (g.lda, g.ldb, g.ldc) = (k_dim, hw_in, hw_out);
        g.a = BatchStrides { offset: 0, outer: 0, inner: cout_g * k_dim };
        g.b = BatchStrides { offset: 0, outer: self.c_in * hw_in, inner: cin_g * hw_in };
        g.c = BatchStrides { offset: 0, outer: self.c_out * hw_out, inner: cout_g * hw_out };
        g.bias_strides = BatchStrides { offset: 0, outer: 0, inner: cout_g };
        g.bias = if bias { GemmBias::Row } else { GemmBias::None };
        (g.act, g.dtype) = (self.act, self.dtype);
        g
    }

    pub(crate) fn is_depthwise(&self) -> bool {
        self.groups > 1 && self.groups == self.c_in && self.c_out.is_multiple_of(self.c_in)
    }

    pub(crate) fn is_pointwise(&self) -> bool {
        self.win == Window2d::square(1, 1, 0)
    }
}

/// Check that the convolution input buffer covers the requested strided view.
pub(crate) fn check_strided_input(
    (op, input_label): (&str, &str),
    x: &wgpu::Buffer,
    n: usize,
    image: usize,
    offset: usize,
    n_stride: usize,
    dtype: DType,
) -> Result<()> {
    shape_error_if!(
        n > 1 && n_stride < image,
        format!("{op}: images {n_stride} elements apart overlap ({image} each)")
    );
    let last = match n.checked_sub(1) {
        Some(last_img) if image > 0 => last_img
            .checked_mul(n_stride)
            .and_then(|v| v.checked_add(offset)?.checked_add(image))
            .ok_or_else(|| shape_err(format!("{op}: input extent overflows")))?,
        _ => 0,
    };
    check_buf(x, last, dtype, input_label)
}

fn check_grad_desc(ctx: &GpuContext, d: &Conv2dDesc) -> Result<(usize, usize)> {
    check_dtype(ctx, d.dtype, "conv2d backward")?;
    d.validate()?;
    d.output()
}

fn coop_grad(ctx: &GpuContext, d: &Conv2dDesc) -> bool {
    d.dtype == DType::F16 && ctx.tensor_cores() && !d.is_depthwise()
}

/// Appends conv window constants (`KH, KW, SH, SW, DH, DW, PH, PW`) to `spec` in fixed order.
pub(super) fn conv_win_spec(
    mut spec: Spec,
    k: (usize, usize),
    s: (usize, usize),
    dil: (usize, usize),
    pad: (i32, i32),
) -> Spec {
    for (name, v) in [
        ("KH", k.0 as u32),
        ("KW", k.1 as u32),
        ("SH", s.0 as u32),
        ("SW", s.1 as u32),
        ("DH", dil.0 as u32),
        ("DW", dil.1 as u32),
    ] {
        spec = spec.u32(name, v);
    }
    spec.i32("PH", pad.0).i32("PW", pad.1)
}

/// Appends the conv window constants (`KH, KW, SH, SW, DH, DW, PH, PW`) to `spec`.
pub(crate) fn conv_spec(spec: Spec, d: &Conv2dDesc) -> Spec {
    conv_win_spec(
        spec,
        d.win.kernel,
        d.win.stride,
        d.win.dilation,
        (d.win.padding.0 as i32, d.win.padding.1 as i32),
    )
}
