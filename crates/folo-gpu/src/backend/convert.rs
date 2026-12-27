//! Translates folo-core op descriptions and folo-gpu errors into kernel/core types.

use folo_core::backend::{OptimStep, Pool2dParams, ReduceOp, UnaryOp, View};
use folo_core::{DType as CoreDType, Error, Layout, Result, Shape};

use super::core_err;
use crate::error::GpuError;
use crate::kernels::conv::Conv2dDesc;
use crate::kernels::elementwise::UnaryOp as GpuUnary;
use crate::kernels::norm::BnAct;
use crate::kernels::optim::OptimUpdate;
use crate::kernels::pool_grad::Pool2d;
use crate::kernels::pooling::Window2d;
use crate::kernels::reduce::ReduceOp as GpuReduce;
use crate::kernels::strided::{Elem, Strided};

pub(super) trait Core<T> {
    fn core(self) -> Result<T>;
}

impl<T> Core<T> for std::result::Result<T, GpuError> {
    fn core(self) -> Result<T> {
        self.map_err(core_err)
    }
}

pub(super) fn elem(d: CoreDType) -> Elem {
    match d {
        CoreDType::F32 => Elem::F32,
        CoreDType::F16 => Elem::F16,
        CoreDType::U8 => Elem::U8,
        CoreDType::U32 => Elem::U32,
        CoreDType::I64 => Elem::I64,
    }
}

/// Kernel float storage type (`F16` stays `F16`, everything else is `F32`).
pub(super) fn kdt(d: CoreDType) -> crate::DType {
    if d == CoreDType::F16 { crate::DType::F16 } else { crate::DType::F32 }
}

/// Refuses `F16` in ops with f32-only kernels.
pub(super) fn f32_only(v: &View<'_>, op: &'static str) -> Result<()> {
    match v.storage.dtype() {
        CoreDType::F16 => Err(Error::UnsupportedDType { op, dtype: CoreDType::F16 }),
        _ => Ok(()),
    }
}

/// Requires `v` to hold `F32` storage.
pub(super) fn require_f32(v: &View<'_>, op: &'static str) -> Result<()> {
    match v.storage.dtype() {
        CoreDType::F32 => Ok(()),
        dtype => Err(Error::UnsupportedDType { op, dtype }),
    }
}

pub(super) fn strided_of(l: &Layout) -> Strided {
    Strided { offset: l.offset(), dims: l.dims().to_vec(), strides: l.strides().to_vec() }
}

pub(super) fn split3(dims: &[usize], dim: usize) -> (usize, usize, usize) {
    (dims[..dim].iter().product(), dims[dim], dims[dim + 1..].iter().product())
}

pub(super) fn nchw(s: &Shape) -> (usize, usize, usize, usize) {
    let d = s.dims();
    (d[0], d[1], d[2], d[3])
}

pub(super) fn pool2d(p: &Pool2dParams) -> Pool2d {
    Pool2d {
        kernel: (p.kernel[0], p.kernel[1]),
        stride: (p.stride[0], p.stride[1]),
        padding: (p.padding[0], p.padding[1]),
    }
}

pub(super) fn pool_window2d(p: &Pool2dParams) -> Window2d {
    Window2d {
        kernel: (p.kernel[0], p.kernel[1]),
        stride: (p.stride[0], p.stride[1]),
        padding: (p.padding[0], p.padding[1]),
        dilation: (1, 1),
    }
}

pub(super) fn reduce_op(op: ReduceOp) -> Option<GpuReduce> {
    Some(match op {
        ReduceOp::Sum => GpuReduce::Sum,
        ReduceOp::Max => GpuReduce::Max,
        ReduceOp::Min => GpuReduce::Min,
        _ => return None,
    })
}

pub(super) fn conv_label(d: &Conv2dDesc) -> String {
    format!(
        "{}->{} k{} s{} g{} {}x{}x{} {:?}",
        d.c_in, d.c_out, d.win.kernel.0, d.win.stride.0, d.groups, d.n, d.h, d.w, d.dtype
    )
}

pub(super) fn optim_update(step: &OptimStep) -> Option<OptimUpdate> {
    macro_rules! map_step {
        ($($v:ident { $($f:ident),* }),* $(,)?) => {
            match *step {
                $(OptimStep::$v { $($f),* } => Some(OptimUpdate::$v { $($f),* }),)*
                _ => None,
            }
        };
    }
    map_step! {
        Sgd { lr, momentum, weight_decay, nesterov },
        SgdDecoupled { lr, momentum, wd_step, nesterov, cautious },
        SgdCautious { lr, momentum, weight_decay, nesterov },
        SgdDecoupledCautious { lr, momentum, wd_step, nesterov, cautious_wd },
        AdamW { decay, beta1, one_minus_beta1, beta2, one_minus_beta2, step_size, bc2_sqrt, eps },
        Axpby { a, b },
    }
}

pub(super) fn conv_act(act: Option<UnaryOp>) -> Option<GpuUnary> {
    Some(match act {
        None => GpuUnary::Identity,
        Some(UnaryOp::Silu) => GpuUnary::Silu,
        Some(UnaryOp::Relu) => GpuUnary::Relu,
        Some(UnaryOp::Sigmoid) => GpuUnary::Sigmoid,
        Some(UnaryOp::Tanh) => GpuUnary::Tanh,
        Some(UnaryOp::Gelu) => GpuUnary::Gelu,
        Some(UnaryOp::Hardswish) => GpuUnary::Hardswish,
        Some(UnaryOp::LeakyRelu(a)) => GpuUnary::LeakyRelu(a),
        Some(_) => return None,
    })
}

pub(super) fn bn_act(act: Option<UnaryOp>) -> Option<BnAct> {
    Some(match act {
        None => BnAct::Identity,
        Some(UnaryOp::Silu) => BnAct::Silu,
        Some(UnaryOp::Relu) => BnAct::Relu,
        Some(_) => return None,
    })
}
