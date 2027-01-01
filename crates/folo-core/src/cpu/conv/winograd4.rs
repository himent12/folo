//! Well-conditioned Winograd F(4x4, 3x3) forward for dense 3x3 stride-1 inference convs using interpolation
//! points `(0, 1/2, -1/2, 1, -1, ∞)` (exact power-of-two butterflies, 4.0× FLOP reduction vs direct).

mod transform;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

use super::winograd::{
    SEG, TileBlock, plane_stride, try_transform_weights_g, winograd_drive, winograd_shape,
};
use super::{ChannelEpilogue, ConvGeom, ConvInput};
use crate::cpu::gemm::MR;
use transform::{input_transform, output_transform};

const MAX_CHANNELS: usize = 2048;

/// Weight transform matrix `G` (6x3) for interpolation points `(0, 1/2, -1/2, 1, -1, ∞)`.
const G4: [[f64; 3]; 6] = [
    [4.0, 0.0, 0.0],
    [8.0 / 3.0, 4.0 / 3.0, 2.0 / 3.0],
    [8.0 / 3.0, -4.0 / 3.0, 2.0 / 3.0],
    [2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0],
    [2.0 / 3.0, -2.0 / 3.0, 2.0 / 3.0],
    [0.0, 0.0, 1.0],
];

/// Whether a dense 3×3 stride-1 padding-1 dilation-1 single-group inference conv with channels
/// `(c_in, c_out)` and output spatial dimensions `(oh, ow)` takes Winograd F(4×4, 3×3).
pub fn uses_winograd4_3x3(c_in: usize, c_out: usize, oh: usize, ow: usize) -> bool {
    let tiles = oh.div_ceil(4).saturating_mul(ow.div_ceil(4));
    let exact_20 = oh >= 20
        && ow >= 20
        && oh.is_multiple_of(4)
        && ow.is_multiple_of(4)
        && c_in.saturating_mul(c_out) >= 8192;
    let large = oh >= 24 && ow >= 24 && ((tiles >= 56 && c_in.saturating_mul(c_out) >= 2048) || tiles >= 200);
    c_in >= 16 && c_out >= 8 && c_in.saturating_add(c_out) <= MAX_CHANNELS && (large || exact_20)
}

/// Whether the inference forward of `g` takes Winograd F(4x4, 3x3) over F(2x2, 3x3) and direct conv.
pub(crate) fn uses_winograd4(g: &ConvGeom) -> bool {
    !super::winograd::arm(4) && winograd_shape(g) && uses_winograd4_3x3(g.c, g.o, g.oh, g.ow)
}

#[cfg(test)]
thread_local! {
    static CALLS4: std::cell::Cell<[usize; 2]> = const { std::cell::Cell::new([0; 2]) };
    static TRANSFORM4_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn calls4() -> [usize; 2] {
    CALLS4.get()
}

#[cfg(test)]
pub(crate) fn transform4_attempts() -> usize {
    TRANSFORM4_ATTEMPTS.get()
}

#[cfg(test)]
fn count4(i: usize) {
    CALLS4.with(|c| {
        let mut v = c.get();
        v[i] += 1;
        c.set(v);
    });
}

/// `U = G g Gᵀ` pre-packed into `[36][o.div_ceil(MR)][c][MR]`; returns `None` if any value is non-finite.
pub(crate) fn try_transform_weights4(wt: &[f32], o: usize, c: usize) -> Option<Vec<f32>> {
    #[cfg(test)]
    TRANSFORM4_ATTEMPTS.with(|n| n.set(n.get() + 1));
    let u = try_transform_weights_g::<6, 36>(wt, o, c, true, |[g0, g1, g2]| {
        std::array::from_fn(|i| {
            let [a0, a1, a2] = G4[i];
            a0 * g0 + a1 * g1 + a2 * g2
        })
    })?;
    #[cfg(test)]
    {
        super::winograd::count(0);
        count4(0);
    }
    Some(u)
}

#[cfg(test)]
pub(crate) fn transform_weights4(wt: &[f32], o: usize, c: usize) -> Vec<f32> {
    try_transform_weights4(wt, o, c).expect("winograd4: transformed weights overflowed f32")
}

/// Forward conv2d via Winograd F(4x4, 3x3) into `out` (`[N, O, OH, OW]`, overwritten).
pub(crate) fn winograd4_forward(
    x: ConvInput<'_>,
    wt: &[f32],
    u: &[f32],
    out: &mut [f32],
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
) {
    winograd4_run(x, wt, u, out, g, epi, None, true);
}

/// [`winograd4_forward`] of only the 4x4 output tiles `tiles[img]`, bit for bit identical on those tiles.
pub(crate) fn winograd4_forward_at(
    x: ConvInput<'_>,
    wt: &[f32],
    u: &[f32],
    out: &mut [f32],
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
    tiles: &[Vec<u32>],
) {
    winograd4_run(x, wt, u, out, g, epi, Some(tiles), true);
}

#[cfg(test)]
pub(crate) fn winograd4_forward_scalar(
    x: ConvInput<'_>,
    wt: &[f32],
    u: &[f32],
    out: &mut [f32],
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
) {
    winograd4_run(x, wt, u, out, g, epi, None, false);
}

#[allow(clippy::too_many_arguments)]
fn winograd4_run(
    x: ConvInput<'_>,
    wt: &[f32],
    u: &[f32],
    out: &mut [f32],
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
    lists: Option<&[Vec<u32>]>,
    allow_simd: bool,
) {
    debug_assert!(winograd_shape(g));
    #[cfg(test)]
    {
        super::winograd::count(1);
        count4(1);
    }
    let (c, o, pm) = (g.c, g.o, g.o.div_ceil(MR));
    let wt_len = o.checked_mul(c).and_then(|v| v.checked_mul(9)).expect("winograd4: weight length overflow");
    let u_len = pm
        .checked_mul(c)
        .and_then(|v| v.checked_mul(MR))
        .and_then(|v| v.checked_mul(36))
        .expect("winograd4: U overflow");
    let out_len =
        g.n.checked_mul(o).and_then(|v| v.checked_mul(g.ohw())).expect("winograd4: output overflow");
    assert!(
        wt.len() == wt_len && u.len() == u_len && out.len() >= out_len,
        "winograd4: buffer size mismatch"
    );
    winograd_drive::<4, 36, 4>(
        x,
        u,
        out,
        g,
        lists,
        |planes, ci0, blk, v| {
            // SAFETY: `winograd_drive` guarantees exclusive ownership of rows `(xi, ci0..ci0 + planes.len())`.
            unsafe { input_transform(planes, ci0, g, blk, v, allow_simd) }
        },
        |m, os, blk, planes, out_ptr| {
            // SAFETY: `winograd_drive` guarantees exclusive ownership of channels `os` in `blk`.
            unsafe {
                output_transform(
                    m,
                    plane_stride(os.len(), blk.tb),
                    os,
                    g,
                    epi,
                    blk,
                    planes,
                    wt,
                    out_ptr,
                    allow_simd,
                )
            }
        },
    );
}
