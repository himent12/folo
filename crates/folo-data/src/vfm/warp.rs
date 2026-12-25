//! Exact augmentation-aligned bilinear VFM feature warping for stride-32 (`P5`) and opt-in
//! stride-16 (`P4`) grids, sharing each donor `.fvfm` record read across both scales.

use crate::error::{DataError, Result};
use crate::warp::Affine;
use std::cell::RefCell;

use super::{VfmLoc, VfmStore};

/// Stride of FOLO's P4 representation (`H / 16 × W / 16`).
pub const VFM_P4_STRIDE: u32 = 16;

/// Stride of FOLO's P5 representation (`H / 32 × W / 32`).
pub const VFM_P5_STRIDE: u32 = 32;

/// Aligned VFM target feature map and binary validity mask for one augmented sample at one stride.
#[derive(Clone, Debug, PartialEq)]
pub struct VfmSample {
    /// Contiguous `[channels, gh, gw]` `f32` L2-normalized target features (CHW).
    pub target: Vec<f32>,
    /// Contiguous `[gh, gw]` `f32` binary validity mask (`1.0` valid, `0.0` pad or missing image).
    pub mask: Vec<f32>,
    /// Feature channels `C_vfm`.
    pub channels: usize,
    /// Grid height (`H / stride`).
    pub gh: usize,
    /// Grid width (`W / stride`).
    pub gw: usize,
}

/// Per-sample aligned VFM target(s): P5 (`stride 32`), plus optional P4 (`stride 16`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VfmSamples {
    pub p5: VfmSample,
    pub p4: Option<VfmSample>,
}

/// One donor image tile placed on a pre-affine canvas (`LetterboxTile` or `mosaic_plane_rect`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct VfmTile {
    /// Dataset index of this donor image.
    pub dataset_index: usize,
    /// Visible rectangle `[x1a, y1a, x2a, y2a]` on the plane.
    pub dst: [i64; 4],
    /// Top-left source pixel `[x1b, y1b]` in the fitted donor image corresponding to `(x1a, y1a)`.
    pub src: [i64; 2],
    /// Full `[width, height]` of the fitted donor image (represents normalized `[0, 1]^2`).
    pub img_size: [u32; 2],
}

/// One object crop pasted by `copy_paste`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PasteOp {
    /// Source crop `[sx0, sy0, sx1, sy1]` in the donor image.
    pub src: [u32; 4],
    /// Destination rect `[dx0, dy0, dx1, dy1]` in the canvas.
    pub dst: [u32; 4],
}

/// Store + dataset-index lookup passed into `TrainTransform` when VFM distillation is enabled.
#[derive(Clone, Copy)]
pub(crate) struct VfmContext<'a> {
    pub store: &'a VfmStore,
    pub lookup: &'a dyn Fn(usize) -> Option<VfmLoc>,
    pub want_p4: bool,
}

thread_local! {
    static VFM_SCRATCH: RefCell<(Vec<u8>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// Validate that `size` has stride-32 P5 (and therefore stride-16 P4) grid dimensions (`>= 32`, multiple of 32).
pub(crate) fn check_vfm_output_size([ow, oh]: [u32; 2]) -> Result<(usize, usize)> {
    if ow < VFM_P5_STRIDE
        || oh < VFM_P5_STRIDE
        || !ow.is_multiple_of(VFM_P5_STRIDE)
        || !oh.is_multiple_of(VFM_P5_STRIDE)
    {
        return Err(DataError::Config(format!(
            "VFM feature distillation requires output dimensions to be multiples of {VFM_P5_STRIDE} (>= {VFM_P5_STRIDE}), got {ow}x{oh}"
        )));
    }
    Ok(((ow / VFM_P5_STRIDE) as usize, (oh / VFM_P5_STRIDE) as usize))
}

#[inline]
fn sample_bilinear_l2_hwc(
    q: &[u8],
    scale: f32,
    [grid_h, grid_w, channels]: [usize; 3],
    [u, v]: [f64; 2],
    tmp: &mut [f32],
    out_target: &mut [f32],
    (hw, cell_idx): (usize, usize),
) {
    let fx = (u * grid_w as f64 - 0.5).clamp(0.0, (grid_w - 1) as f64);
    let fy = (v * grid_h as f64 - 0.5).clamp(0.0, (grid_h - 1) as f64);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(grid_w - 1);
    let y1 = (y0 + 1).min(grid_h - 1);
    let wx = (fx - x0 as f64) as f32;
    let wy = (fy - y0 as f64) as f32;
    let (w00, w01, w10, w11) =
        ((1.0 - wy) * (1.0 - wx) * scale, (1.0 - wy) * wx * scale, wy * (1.0 - wx) * scale, wy * wx * scale);
    let s00 = &q[(y0 * grid_w + x0) * channels..][..channels];
    let s01 = &q[(y0 * grid_w + x1) * channels..][..channels];
    let s10 = &q[(y1 * grid_w + x0) * channels..][..channels];
    let s11 = &q[(y1 * grid_w + x1) * channels..][..channels];

    let mut norm_sq = 0.0f32;
    for (ch, slot) in tmp.iter_mut().enumerate().take(channels) {
        let val = w00 * (s00[ch] as i8 as f32)
            + w01 * (s01[ch] as i8 as f32)
            + w10 * (s10[ch] as i8 as f32)
            + w11 * (s11[ch] as i8 as f32);
        *slot = val;
        norm_sq += val * val;
    }
    let inv_norm = 1.0 / norm_sq.sqrt().max(1e-6);
    for (ch, &val) in tmp[..channels].iter().enumerate() {
        out_target[ch * hw + cell_idx] = val * inv_norm;
    }
}

fn empty_sample(channels: usize, gh: usize, gw: usize) -> VfmSample {
    let hw = gh * gw;
    VfmSample { target: vec![0.0f32; channels * hw], mask: vec![0.0f32; hw], channels, gh, gw }
}

/// Map every cell center `((gx + 0.5) * stride, (gy + 0.5) * stride)` back through `inv` into its owning
/// donor tile and normalized `(u, v) ∈ [0, 1]^2`. Shared verbatim between P5 (`stride 32`) and P4 (`stride 16`).
fn map_tiles_to_grid(
    tiles: &[VfmTile],
    inv: &Affine,
    [ow, oh]: [u32; 2],
    stride: u32,
    flip_ud: bool,
    flip_lr: bool,
    tile_used: &mut [bool; 4],
) -> Vec<Option<(u8, f64, f64)>> {
    let (gw, gh) = ((ow / stride) as usize, (oh / stride) as usize);
    let stride_f = f64::from(stride);
    let mut hits: Vec<Option<(u8, f64, f64)>> = vec![None; gh * gw];
    for gy in 0..gh {
        let src_gy = if flip_ud { gh - 1 - gy } else { gy };
        let cy = (src_gy as f64 + 0.5) * stride_f;
        for gx in 0..gw {
            let src_gx = if flip_lr { gw - 1 - gx } else { gx };
            let cx = (src_gx as f64 + 0.5) * stride_f;
            let (px, py) = inv.apply(cx, cy);
            for (ti, tile) in tiles.iter().enumerate() {
                if px >= tile.dst[0] as f64
                    && px < tile.dst[2] as f64
                    && py >= tile.dst[1] as f64
                    && py < tile.dst[3] as f64
                    && tile.img_size[0] > 0
                    && tile.img_size[1] > 0
                {
                    let sx = px - tile.dst[0] as f64 + tile.src[0] as f64;
                    let sy = py - tile.dst[1] as f64 + tile.src[1] as f64;
                    let u = (sx / tile.img_size[0] as f64).clamp(0.0, 1.0);
                    let v = (sy / tile.img_size[1] as f64).clamp(0.0, 1.0);
                    hits[gy * gw + gx] = Some((ti as u8, u, v));
                    tile_used[ti] = true;
                    break;
                }
            }
        }
    }
    hits
}

fn fill_grid_from_donor(
    q: &[u8],
    scale: f32,
    src_dims: [usize; 3],
    ti: usize,
    hits: &[Option<(u8, f64, f64)>],
    tmp: &mut [f32],
    out: &mut VfmSample,
) {
    let hw = out.gh * out.gw;
    for (p, hit) in hits.iter().enumerate() {
        if let Some((hti, u, v)) = *hit
            && hti as usize == ti
        {
            sample_bilinear_l2_hwc(q, scale, src_dims, [u, v], tmp, &mut out.target, (hw, p));
            out.mask[p] = 1.0;
        }
    }
}

/// Bilinearly warp precomputed VFM features from `tiles` through affine `m` (and optional flips)
/// onto the stride-32 P5 grid — and, when `ctx.want_p4`, also onto the stride-16 P4 grid in the
/// same pass over each donor record buffer (zero extra positional file reads).
pub(crate) fn warp_vfm_from_tiles(
    ctx: &VfmContext<'_>,
    tiles: &[VfmTile],
    m: &Affine,
    out_size: [u32; 2],
    flip_ud: bool,
    flip_lr: bool,
) -> Result<VfmSamples> {
    let (gw5, gh5) = check_vfm_output_size(out_size)?;
    let c = ctx.store.channels();
    let mut p5 = empty_sample(c, gh5, gw5);
    let mut p4 = ctx.want_p4.then(|| empty_sample(c, gh5 * 2, gw5 * 2));
    let Some(inv) = m.inverse() else {
        return Ok(VfmSamples { p5, p4 });
    };

    debug_assert!(tiles.len() <= 4);
    let mut tile_used = [false; 4];
    let hits_p5 = map_tiles_to_grid(tiles, &inv, out_size, VFM_P5_STRIDE, flip_ud, flip_lr, &mut tile_used);
    let hits_p4 = ctx
        .want_p4
        .then(|| map_tiles_to_grid(tiles, &inv, out_size, VFM_P4_STRIDE, flip_ud, flip_lr, &mut tile_used));

    let (grid_h, grid_w, rec_bytes) = (ctx.store.grid_h(), ctx.store.grid_w(), ctx.store.record_bytes());
    VFM_SCRATCH.with(|cell| -> Result<()> {
        let mut scratch = cell.borrow_mut();
        let (rec_buf, tmp) = &mut *scratch;
        if rec_buf.len() != rec_bytes {
            rec_buf.resize(rec_bytes, 0);
        }
        if tmp.len() < c {
            tmp.resize(c, 0.0);
        }
        let mut last_loc: Option<VfmLoc> = None;
        let mut last_scale = 0.0f32;
        for (ti, tile) in tiles.iter().enumerate() {
            if !tile_used[ti] {
                continue;
            }
            let Some(loc) = (ctx.lookup)(tile.dataset_index) else {
                continue;
            };
            if last_loc != Some(loc) {
                last_scale = ctx.store.read_record_raw(loc, rec_buf)?;
                last_loc = Some(loc);
            }
            let q = &rec_buf[4..];
            fill_grid_from_donor(q, last_scale, [grid_h, grid_w, c], ti, &hits_p5, tmp, &mut p5);
            if let (Some(h4), Some(out4)) = (hits_p4.as_deref(), p4.as_mut()) {
                fill_grid_from_donor(q, last_scale, [grid_h, grid_w, c], ti, h4, tmp, out4);
            }
        }
        Ok(())
    })?;

    Ok(VfmSamples { p5, p4 })
}

fn map_copy_paste_to_grid(
    gh: usize,
    gw: usize,
    stride: u32,
    donor_size: [u32; 2],
    pastes: &[PasteOp],
) -> Vec<(usize, f64, f64)> {
    let stride_f = f64::from(stride);
    let mut cell_uv = Vec::new();
    for gy in 0..gh {
        let cy = (gy as f64 + 0.5) * stride_f;
        for gx in 0..gw {
            let cx = (gx as f64 + 0.5) * stride_f;
            if let Some(op) = pastes.iter().rev().find(|op| {
                cx >= op.dst[0] as f64
                    && cx < op.dst[2] as f64
                    && cy >= op.dst[1] as f64
                    && cy < op.dst[3] as f64
            }) {
                let dw = (op.dst[2] - op.dst[0]) as f64;
                let dh = (op.dst[3] - op.dst[1]) as f64;
                let sx = op.src[0] as f64 + (cx - op.dst[0] as f64) * (op.src[2] - op.src[0]) as f64 / dw;
                let sy = op.src[1] as f64 + (cy - op.dst[1] as f64) * (op.src[3] - op.src[1]) as f64 / dh;
                let u = (sx / donor_size[0] as f64).clamp(0.0, 1.0);
                let v = (sy / donor_size[1] as f64).clamp(0.0, 1.0);
                cell_uv.push((gy * gw + gx, u, v));
            }
        }
    }
    cell_uv
}

fn clear_cells(dst: &mut VfmSample, cells: &[(usize, f64, f64)]) {
    let hw = dst.gh * dst.gw;
    for &(p, _, _) in cells {
        for ch in 0..dst.channels {
            dst.target[ch * hw + p] = 0.0;
        }
        dst.mask[p] = 0.0;
    }
}

fn fill_paste_cells(
    q: &[u8],
    scale: f32,
    src_dims: [usize; 3],
    cells: &[(usize, f64, f64)],
    tmp: &mut [f32],
    dst: &mut VfmSample,
) {
    let hw = dst.gh * dst.gw;
    for &(p, u, v) in cells {
        sample_bilinear_l2_hwc(q, scale, src_dims, [u, v], tmp, &mut dst.target, (hw, p));
        dst.mask[p] = 1.0;
    }
}

/// Update `dst` P5 (and optional P4) VFM cells overwritten by `copy_paste` crops from `donor_index`,
/// sharing a single `.fvfm` record read across both scales.
pub(crate) fn apply_copy_paste_vfm(
    ctx: &VfmContext<'_>,
    dst: &mut VfmSamples,
    donor_index: usize,
    donor_size: [u32; 2],
    pastes: &[PasteOp],
) -> Result<()> {
    if pastes.is_empty() || donor_size[0] == 0 || donor_size[1] == 0 {
        return Ok(());
    }
    let uv_p5 = map_copy_paste_to_grid(dst.p5.gh, dst.p5.gw, VFM_P5_STRIDE, donor_size, pastes);
    let uv_p4 =
        dst.p4.as_ref().map(|p4| map_copy_paste_to_grid(p4.gh, p4.gw, VFM_P4_STRIDE, donor_size, pastes));
    if uv_p5.is_empty() && uv_p4.as_ref().is_none_or(Vec::is_empty) {
        return Ok(());
    }
    let Some(loc) = (ctx.lookup)(donor_index) else {
        clear_cells(&mut dst.p5, &uv_p5);
        if let (Some(p4), Some(cells)) = (dst.p4.as_mut(), uv_p4.as_deref()) {
            clear_cells(p4, cells);
        }
        return Ok(());
    };
    let (c, grid_h, grid_w, rec_bytes) =
        (dst.p5.channels, ctx.store.grid_h(), ctx.store.grid_w(), ctx.store.record_bytes());
    VFM_SCRATCH.with(|cell| -> Result<()> {
        let mut scratch = cell.borrow_mut();
        let (rec_buf, tmp) = &mut *scratch;
        if rec_buf.len() != rec_bytes {
            rec_buf.resize(rec_bytes, 0);
        }
        if tmp.len() < c {
            tmp.resize(c, 0.0);
        }
        let scale = ctx.store.read_record_raw(loc, rec_buf)?;
        let q = &rec_buf[4..];
        fill_paste_cells(q, scale, [grid_h, grid_w, c], &uv_p5, tmp, &mut dst.p5);
        if let (Some(p4), Some(cells)) = (dst.p4.as_mut(), uv_p4.as_deref()) {
            fill_paste_cells(q, scale, [grid_h, grid_w, c], cells, tmp, p4);
        }
        Ok(())
    })
}

fn blend_mixup_sample(a: &mut VfmSample, b: &VfmSample, wa: u32) {
    debug_assert_eq!((a.channels, a.gh, a.gw), (b.channels, b.gh, b.gw));
    let (c, hw) = (a.channels, a.gh * a.gw);
    let lam = wa as f32 / 256.0;
    let lam_b = 1.0 - lam;
    VFM_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let tmp = &mut scratch.1;
        if tmp.len() < c {
            tmp.resize(c, 0.0);
        }
        for p in 0..hw {
            match (a.mask[p] > 0.0, b.mask[p] > 0.0) {
                (true, true) => {
                    let mut norm_sq = 0.0f32;
                    for (ch, slot) in tmp.iter_mut().enumerate().take(c) {
                        let off = ch * hw + p;
                        let val = lam * a.target[off] + lam_b * b.target[off];
                        *slot = val;
                        norm_sq += val * val;
                    }
                    let inv = 1.0 / norm_sq.sqrt().max(1e-6);
                    for (ch, &val) in tmp[..c].iter().enumerate() {
                        a.target[ch * hw + p] = val * inv;
                    }
                    a.mask[p] = 1.0;
                }
                (true, false) => {}
                (false, true) => {
                    for ch in 0..c {
                        let off = ch * hw + p;
                        a.target[off] = b.target[off];
                    }
                    a.mask[p] = 1.0;
                }
                (false, false) => {}
            }
        }
    });
}

/// Blend two aligned P5 (and optional P4) VFM samples under mixup (`lam = wa / 256.0`), L2-normalizing valid cells.
pub(crate) fn blend_mixup_vfm(a: &mut VfmSamples, b: &VfmSamples, wa: u32) {
    blend_mixup_sample(&mut a.p5, &b.p5, wa);
    if let (Some(a4), Some(b4)) = (a.p4.as_mut(), b.p4.as_ref()) {
        blend_mixup_sample(a4, b4, wa);
    }
}

fn flip_sample_in_place(vfm: &mut VfmSample, flip_ud: bool, flip_lr: bool) {
    let (c, gh, gw) = (vfm.channels, vfm.gh, vfm.gw);
    let hw = gh * gw;
    if flip_ud {
        for ch in 0..c {
            let plane = &mut vfm.target[ch * hw..(ch + 1) * hw];
            for gy in 0..gh / 2 {
                let (top, bot) = plane.split_at_mut((gh - 1 - gy) * gw);
                top[gy * gw..(gy + 1) * gw].swap_with_slice(&mut bot[..gw]);
            }
        }
        for gy in 0..gh / 2 {
            let (top, bot) = vfm.mask.split_at_mut((gh - 1 - gy) * gw);
            top[gy * gw..(gy + 1) * gw].swap_with_slice(&mut bot[..gw]);
        }
    }
    if flip_lr {
        for ch in 0..c {
            let plane = &mut vfm.target[ch * hw..(ch + 1) * hw];
            for row in plane.chunks_exact_mut(gw) {
                row.reverse();
            }
        }
        for row in vfm.mask.chunks_exact_mut(gw) {
            row.reverse();
        }
    }
}

/// Flip aligned P5 (and optional P4) VFM samples vertically and/or horizontally in place.
pub(crate) fn flip_vfm_in_place(vfm: &mut VfmSamples, flip_ud: bool, flip_lr: bool) {
    flip_sample_in_place(&mut vfm.p5, flip_ud, flip_lr);
    if let Some(p4) = vfm.p4.as_mut() {
        flip_sample_in_place(p4, flip_ud, flip_lr);
    }
}

/// Collated batch VFM buffers for one scale: `(target, mask, shape)`.
pub(crate) type CollatedVfm = (Option<Vec<f32>>, Option<Vec<f32>>, Option<[usize; 4]>);

fn collate_scale(
    samples: &[Option<VfmSamples>],
    pick: impl Fn(&VfmSamples) -> Option<&VfmSample>,
) -> CollatedVfm {
    let Some(first) = samples.first().and_then(Option::as_ref).and_then(&pick) else {
        return (None, None, None);
    };
    let (n, c, gh, gw) = (samples.len(), first.channels, first.gh, first.gw);
    let mut target = Vec::with_capacity(n * c * gh * gw);
    let mut mask = Vec::with_capacity(n * gh * gw);
    for s in samples {
        let v =
            s.as_ref().and_then(&pick).expect("all samples in a VFM-enabled batch carry aligned VfmSample");
        debug_assert_eq!((v.channels, v.gh, v.gw), (c, gh, gw));
        target.extend_from_slice(&v.target);
        mask.extend_from_slice(&v.mask);
    }
    (Some(target), Some(mask), Some([n, c, gh, gw]))
}

/// Collate per-sample VFM feature maps into contiguous P5 (`[B, C_vfm, H/32, W/32]`) and optional P4
/// (`[B, C_vfm, H/16, W/16]`) batch buffers.
pub(crate) fn collate_vfm_dual(samples: &[Option<VfmSamples>]) -> (CollatedVfm, CollatedVfm) {
    (collate_scale(samples, |s| Some(&s.p5)), collate_scale(samples, |s| s.p4.as_ref()))
}
