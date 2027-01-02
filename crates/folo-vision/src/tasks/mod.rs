//! What the classification ([`crate::classify`]) and oriented-box ([`crate::obb`]) models share: their `.folo`
//! metadata and the setup of a training run.

pub(crate) mod fit;
pub(crate) mod io;

use folo_core::{DType, Tensor};

crate::short_fns!(
    pub(crate) fn host_f32(t: &Tensor) -> folo_core::Result<Vec<f32>> => { let t = t.detach(); if t.dtype() == DType::F32 { t.to_vec() } else { t.to_dtype(DType::F32)?.to_vec() } } => "The values of a tensor of any device and float type, on the host.";
);
