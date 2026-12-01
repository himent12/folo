//! WebAssembly SIMD128 4-tile input (`Bᵀ d B`) and output (`Aᵀ M A`) transforms for Winograd F(2x2, 3x3),
//! bitwise identical to the scalar transform.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

use super::winograd::{TileBlock, winograd2_input_body, winograd2_output_body};
use super::{ChannelEpilogue, ConvGeom};
use crate::backend::UnaryOp;

#[inline(always)]
unsafe fn deint4_wasm(ptr: *const f32) -> (v128, v128) {
    // SAFETY: caller guarantees >= 8 floats at `ptr`.
    let (x0, x1) = unsafe { (v128_load(ptr as *const v128), v128_load(ptr.add(4) as *const v128)) };
    (i32x4_shuffle::<0, 2, 4, 6>(x0, x1), i32x4_shuffle::<1, 3, 5, 7>(x0, x1))
}

/// Explicit Wasm SIMD128 4-tile input transform (`Bᵀ d B`).
///
/// # Safety
/// Same pointer ownership contract as `winograd::input_transform`.
pub(super) unsafe fn input_transform_wasm(
    planes: &[&[f32]],
    ci0: usize,
    g: &ConvGeom,
    blk: TileBlock<'_>,
    v: *mut f32,
) {
    winograd2_input_body!(
        planes: planes, ci0: ci0, g: g, blk: blk, v: v,
        simd: {
            lanes: 4, deint: deint4_wasm,
            load: |p: *const f32| v128_load(p as *const v128),
            store: |p: *mut f32, val: v128| v128_store(p as *mut v128, val),
            add: f32x4_add, sub: f32x4_sub
        }
    );
}

#[inline(always)]
fn apply_epi_wasm(v: v128, act: Option<UnaryOp>, bv: v128) -> v128 {
    let (x, zero) = (f32x4_add(v, bv), f32x4_splat(0.0));
    match act {
        None => x,
        Some(UnaryOp::Silu) => crate::cpu::elementwise::silu4_wasm(x),
        Some(UnaryOp::Relu) => f32x4_pmax(zero, x),
        Some(UnaryOp::LeakyRelu(a)) => v128_bitselect(x, f32x4_mul(f32x4_splat(a), x), f32x4_gt(x, zero)),
        Some(UnaryOp::Hardswish) => {
            let c = f32x4_pmin(f32x4_pmax(f32x4_add(x, f32x4_splat(3.0)), zero), f32x4_splat(6.0));
            f32x4_mul(f32x4_mul(x, c), f32x4_splat(1.0 / 6.0))
        }
        _ => unreachable!(),
    }
}

/// Explicit Wasm SIMD128 4-tile output transform (`Aᵀ M A`) with fused register epilogue.
///
/// # Safety
/// Same pointer ownership contract as `winograd::output_transform`.
pub(super) unsafe fn output_transform_wasm(
    m: &[f32],
    mo: usize,
    o0: usize,
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
    blk: TileBlock<'_>,
    out: *mut f32,
) {
    winograd2_output_body!(
        m: m, mo: mo, o0: o0, g: g, epi: epi, blk: blk, out: out,
        simd: {
            lanes: 4, splat: f32x4_splat,
            load: |p: *const f32| v128_load(p as *const v128),
            store: |p: *mut f32, val: v128| v128_store(p as *mut v128, val),
            add: f32x4_add, sub: f32x4_sub,
            interleave: |ye, yo| (i32x4_shuffle::<0, 4, 1, 5>(ye, yo), i32x4_shuffle::<2, 6, 3, 7>(ye, yo)),
            apply_epi: apply_epi_wasm
        }
    );
}
