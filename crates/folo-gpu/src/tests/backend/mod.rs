//! The folo-core backend against folo-core's CPU backend: every op the trait dispatches, forward and (through
//! autograd) backward, on seeded random data with strided, broadcast and odd-sized operands.
//!
//! Tolerances: elementwise ops match to `1e-5` relative (GPU `exp` / `tanh` / `pow` are a few ulp from the
//! CPU's); reductions, GEMM and convolutions to `1e-4` relative + a small absolute term scaled to the
//! reduction length (different summation order, FMA); copies, casts and index ops exactly.

mod adaln_swiglu;
mod batch_norm;
mod conv;
mod conv_cat;
mod depthwise;
mod elementwise;
mod fixtures;
mod group_norm;
mod group_norm_film_act;
mod index;
mod matmul;
mod norm;
mod norm_one_pass;
mod norm_planes;
mod norm_residual;
mod norm_warp;
mod pooling;
mod reduce;
mod transfer;

pub(crate) use fixtures::{FreshCtx, assert_close_t, dev, device, f16_dtypes, randn};
