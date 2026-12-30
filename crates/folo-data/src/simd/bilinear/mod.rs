//! Bit-exact fixed-point bilinear sampling kernels, shared by `warp/`, `resize/`, `letterbox.rs` and copy-paste.
//!
//! Every pixel is `(Σ c_ij * wx_i * wy_j + 2^21) >> 22` over its four neighbours, with weights of 11 bits.

mod general;
mod separable;

pub(crate) use general::{Line, sample_line};
pub(crate) use separable::{
    Columns, RowPair, Scale, blend_to_planar_f32, blend_to_planar_u8, blend_to_rgb, blend_to_rgb0_u32,
};

pub(crate) const WBITS: u32 = 11;
pub(crate) const WONE: u32 = 1 << WBITS;
pub(crate) const ROUND: u32 = 1 << (2 * WBITS - 1);
pub(crate) const SHIFT: u32 = 2 * WBITS;

/// Blends one pixel from its neighbours: top left, top right, bottom left, bottom right.
#[inline(always)]
pub(crate) fn bilerp_px(c: [[u8; 3]; 4], wx: u32, wy: u32) -> [u8; 3] {
    let (iwx, iwy) = (WONE - wx, WONE - wy);
    std::array::from_fn(|ch| {
        let t = c[0][ch] as u32 * iwx + c[1][ch] as u32 * wx;
        let u = c[2][ch] as u32 * iwx + c[3][ch] as u32 * wx;
        ((t * iwy + u * wy + ROUND) >> SHIFT) as u8
    })
}
