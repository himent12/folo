//! Spatial codecs mapping RGB pixels (`[0, 1]`) to and from the world model's latent space (`[-1, 1]`),
//! plus deterministic RGB [`Image`] ↔ tensor helpers.

use folo_core::{DType, Device, Tensor};
use folo_data::Image;

use crate::error::{Result, WorldError};

/// Spatial encoder/decoder interface between RGB frames (`[B, 3, H, W]` in `[0, 1]`) and model latents
/// (`[B, C_z, H / s, W / s]`).
///
/// Pixel-space diffusion/flow models use [`PixelIdentityCodec`]; future latent-space codecs (VAE / VQ /
/// DC-AE) implement the same trait so samplers and [`crate::RolloutEngine`] remain codec-agnostic.
pub trait SpatialCodec: Send + Sync {
    /// Number of channels in the latent representation (`3` for [`PixelIdentityCodec`]).
    fn latent_channels(&self) -> usize;

    /// Integer spatial downsampling factor `s >= 1` (`1` for [`PixelIdentityCodec`]).
    fn spatial_downsample(&self) -> usize;

    /// Encode RGB pixels `[B, 3, H, W]` in `[0, 1]` into latents `[B, C_z, H / s, W / s]`.
    fn encode(&self, pixels: &Tensor) -> Result<Tensor>;

    /// Decode latents `[B, C_z, H / s, W / s]` back into RGB pixels `[B, 3, H, W]` in `[0, 1]`.
    fn decode(&self, latents: &Tensor) -> Result<Tensor>;

    /// True ONLY when this codec is the linear `[0, 1] <-> [-1, 1]` pixel identity transform
    /// ([`PixelIdentityCodec`]), allowing callers to skip redundant rescale passes.
    fn is_pixel_identity(&self) -> bool {
        false
    }
}

/// Identity spatial codec mapping `[0, 1]` RGB pixels linearly to `[-1, 1]` and back.
#[derive(Debug, Clone, Copy, Default)]
pub struct PixelIdentityCodec;

/// Shared static instance of [`PixelIdentityCodec`].
pub static PIXEL_IDENTITY_CODEC: PixelIdentityCodec = PixelIdentityCodec;

impl SpatialCodec for PixelIdentityCodec {
    fn latent_channels(&self) -> usize {
        3
    }

    fn spatial_downsample(&self) -> usize {
        1
    }

    fn is_pixel_identity(&self) -> bool {
        true
    }

    fn encode(&self, pixels: &Tensor) -> Result<Tensor> {
        let (_, c, _, _) = pixels.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "PixelIdentityCodec::encode: expected [B, 3, H, W], got {:?}",
                pixels.dims()
            ))
        })?;
        if c != 3 {
            return Err(WorldError::Invalid(format!(
                "PixelIdentityCodec::encode: expected 3 channels, got {c}"
            )));
        }
        Ok(pixels.mul_scalar(2.0)?.sub_scalar(1.0)?)
    }

    fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        let (_, c, _, _) = latents.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "PixelIdentityCodec::decode: expected [B, 3, H, W], got {:?}",
                latents.dims()
            ))
        })?;
        if c != 3 {
            return Err(WorldError::Invalid(format!(
                "PixelIdentityCodec::decode: expected 3 channels, got {c}"
            )));
        }
        Ok(latents.clamp(-1.0, 1.0)?.add_scalar(1.0)?.mul_scalar(0.5)?)
    }
}

/// Exact lookup table mapping `u8` pixel values `0..=255` to `[-1.0, 1.0]`.
const U8_TO_NEG_ONE_ONE: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = i as f32 * (2.0 / 255.0) - 1.0;
        i += 1;
    }
    t[255] = 1.0;
    t
};

/// Convert an interleaved RGB [`Image`] into planar `[1, 3, H, W]` `f32` values in `[-1.0, 1.0]`.
pub fn image_to_neg_one_tensor(img: &Image, device: Device, dtype: DType) -> Result<Tensor> {
    let (w, h) = (img.width as usize, img.height as usize);
    let plane = w * h;
    if img.data.len() != plane * 3 {
        return Err(WorldError::Invalid(format!(
            "image buffer length {} does not match {}x{}x3",
            img.data.len(),
            w,
            h
        )));
    }
    let mut planar = vec![0.0f32; 3 * plane];
    let (r, rest) = planar.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    for (idx, px) in img.data.as_chunks::<3>().0.iter().enumerate() {
        r[idx] = U8_TO_NEG_ONE_ONE[px[0] as usize];
        g[idx] = U8_TO_NEG_ONE_ONE[px[1] as usize];
        b[idx] = U8_TO_NEG_ONE_ONE[px[2] as usize];
    }
    let mut t = Tensor::from_vec(planar, [1, 3, h, w])?;
    if dtype != DType::F32 {
        t = t.to_dtype(dtype)?;
    }
    if !device.is_cpu() {
        t = t.to_device(device)?;
    }
    Ok(t)
}

/// Stack `context_len` RGB [`Image`]s into a `[1, 3 * context_len, H, W]` tensor in `[-1.0, 1.0]`.
///
/// If fewer than `context_len` frames are supplied, the earliest frame is repeated at the front; if more
/// are supplied, the last `context_len` frames are taken.
pub fn images_to_context_tensor(
    frames: &[Image],
    context_len: usize,
    expected_size: [u32; 2],
    device: Device,
    dtype: DType,
) -> Result<Tensor> {
    if frames.is_empty() {
        return Err(WorldError::Invalid("context frames cannot be empty".into()));
    }
    if context_len == 0 {
        return Err(WorldError::Invalid("context_len must be >= 1".into()));
    }
    let [ew, eh] = expected_size;
    let (w, h) = (ew as usize, eh as usize);
    let plane = w * h;
    let frame_elems = 3 * plane;
    let mut buf = vec![0.0f32; context_len * frame_elems];

    let pad = context_len.saturating_sub(frames.len());
    let src_start = frames.len().saturating_sub(context_len);
    for slot in 0..context_len {
        let img = if slot < pad { &frames[0] } else { &frames[src_start + (slot - pad)] };
        if img.width != ew || img.height != eh {
            return Err(WorldError::Invalid(format!(
                "context frame {} has resolution {}x{}, expected {}x{}",
                slot, img.width, img.height, ew, eh
            )));
        }
        if img.data.len() != frame_elems {
            return Err(WorldError::Invalid(format!(
                "context frame {} buffer length {} does not match {}x{}x3",
                slot,
                img.data.len(),
                w,
                h
            )));
        }
        let dst = &mut buf[slot * frame_elems..(slot + 1) * frame_elems];
        let (r, rest) = dst.split_at_mut(plane);
        let (g, b) = rest.split_at_mut(plane);
        for (idx, px) in img.data.as_chunks::<3>().0.iter().enumerate() {
            r[idx] = U8_TO_NEG_ONE_ONE[px[0] as usize];
            g[idx] = U8_TO_NEG_ONE_ONE[px[1] as usize];
            b[idx] = U8_TO_NEG_ONE_ONE[px[2] as usize];
        }
    }
    let mut t = Tensor::from_vec(buf, [1, 3 * context_len, h, w])?;
    if dtype != DType::F32 {
        t = t.to_dtype(dtype)?;
    }
    if !device.is_cpu() {
        t = t.to_device(device)?;
    }
    Ok(t)
}

/// Stack `B` episodes' `context_len` RGB [`Image`]s into a `[B, 3 * context_len, H, W]` tensor in
/// `[-1.0, 1.0]` with a single host-to-device upload.
pub(crate) fn images_batch_to_context_tensor(
    episodes: &[&[Image]],
    context_len: usize,
    expected_size: [u32; 2],
    device: Device,
    dtype: DType,
) -> Result<Tensor> {
    if episodes.is_empty() {
        return Err(WorldError::Invalid("context episode batch cannot be empty".into()));
    }
    if context_len == 0 {
        return Err(WorldError::Invalid("context_len must be >= 1".into()));
    }
    let b = episodes.len();
    let [ew, eh] = expected_size;
    let (w, h) = (ew as usize, eh as usize);
    let plane = w * h;
    let frame_elems = 3 * plane;
    let ep_elems = context_len * frame_elems;
    let total_elems = b.checked_mul(ep_elems).ok_or_else(|| {
        WorldError::Invalid(format!("context batch tensor [{b}, {}, {h}, {w}] overflows", 3 * context_len))
    })?;
    let mut buf = vec![0.0f32; total_elems];

    for (ep_idx, frames) in episodes.iter().enumerate() {
        if frames.is_empty() {
            return Err(WorldError::Invalid(format!("context frames for branch {ep_idx} cannot be empty")));
        }
        let pad = context_len.saturating_sub(frames.len());
        let src_start = frames.len().saturating_sub(context_len);
        let ep_dst = &mut buf[ep_idx * ep_elems..(ep_idx + 1) * ep_elems];
        for slot in 0..context_len {
            let img = if slot < pad { &frames[0] } else { &frames[src_start + (slot - pad)] };
            if img.width != ew || img.height != eh {
                return Err(WorldError::Invalid(format!(
                    "context frame {} of branch {ep_idx} has resolution {}x{}, expected {}x{}",
                    slot, img.width, img.height, ew, eh
                )));
            }
            if img.data.len() != frame_elems {
                return Err(WorldError::Invalid(format!(
                    "context frame {} of branch {ep_idx} buffer length {} does not match {}x{}x3",
                    slot,
                    img.data.len(),
                    w,
                    h
                )));
            }
            let dst = &mut ep_dst[slot * frame_elems..(slot + 1) * frame_elems];
            let (r, rest) = dst.split_at_mut(plane);
            let (g, bl) = rest.split_at_mut(plane);
            for (idx, px) in img.data.as_chunks::<3>().0.iter().enumerate() {
                r[idx] = U8_TO_NEG_ONE_ONE[px[0] as usize];
                g[idx] = U8_TO_NEG_ONE_ONE[px[1] as usize];
                bl[idx] = U8_TO_NEG_ONE_ONE[px[2] as usize];
            }
        }
    }
    let mut t = Tensor::from_vec(buf, [b, 3 * context_len, h, w])?;
    if dtype != DType::F32 {
        t = t.to_dtype(dtype)?;
    }
    if !device.is_cpu() {
        t = t.to_device(device)?;
    }
    Ok(t)
}

/// Convert a `[1, 3, H, W]` (or `[3, H, W]`) tensor in `[-1.0, 1.0]` back to an RGB [`Image`].
pub fn neg_one_tensor_to_image(frame: &Tensor) -> Result<Image> {
    let (h, w) = match frame.dims() {
        [1, 3, h, w] => (*h, *w),
        [3, h, w] => (*h, *w),
        dims => {
            return Err(WorldError::Invalid(format!(
                "neg_one_tensor_to_image: expected [1, 3, H, W] or [3, H, W], got {dims:?}"
            )));
        }
    };
    let cpu = if frame.dtype() == DType::F32 {
        frame.to_device(Device::Cpu)?
    } else {
        frame.to_dtype(DType::F32)?.to_device(Device::Cpu)?
    };
    let vals = cpu.to_vec::<f32>()?;
    let plane = h * w;
    let (r, rest) = vals.split_at(plane);
    let (g, b) = rest.split_at(plane);
    let mut rgb = vec![0u8; 3 * plane];
    for i in 0..plane {
        rgb[i * 3] = neg_one_to_u8(r[i]);
        rgb[i * 3 + 1] = neg_one_to_u8(g[i]);
        rgb[i * 3 + 2] = neg_one_to_u8(b[i]);
    }
    Ok(Image { width: w as u32, height: h as u32, data: rgb })
}

/// Convert a `[1, 3, H, W]` or `[3, H, W]` tensor in `[-1.0, 1.0]` to an RGB [`Image`], returning
/// `Ok(None)` if any value in `frame` is non-finite (`NaN` or `±inf`).
pub fn neg_one_tensor_to_image_checked(frame: &Tensor) -> Result<Option<Image>> {
    let (h, w) = match frame.dims() {
        [1, 3, h, w] => (*h, *w),
        [3, h, w] => (*h, *w),
        dims => {
            return Err(WorldError::Invalid(format!(
                "neg_one_tensor_to_image_checked: expected [1, 3, H, W] or [3, H, W], got {dims:?}"
            )));
        }
    };
    let cpu = if frame.dtype() == DType::F32 {
        frame.to_device(Device::Cpu)?
    } else {
        frame.to_dtype(DType::F32)?.to_device(Device::Cpu)?
    };
    let vals = cpu.to_vec::<f32>()?;
    if !vals.iter().all(|v| v.is_finite()) {
        return Ok(None);
    }
    let plane = h * w;
    let (r, rest) = vals.split_at(plane);
    let (g, b) = rest.split_at(plane);
    let mut rgb = vec![0u8; 3 * plane];
    for i in 0..plane {
        rgb[i * 3] = neg_one_to_u8(r[i]);
        rgb[i * 3 + 1] = neg_one_to_u8(g[i]);
        rgb[i * 3 + 2] = neg_one_to_u8(b[i]);
    }
    Ok(Some(Image { width: w as u32, height: h as u32, data: rgb }))
}

/// Return `true` iff every element in `tensor` is finite (`!NaN && !Inf`).
pub fn tensor_all_finite(tensor: &Tensor) -> Result<bool> {
    let cpu = if tensor.dtype() == DType::F32 {
        tensor.to_device(Device::Cpu)?
    } else {
        tensor.to_dtype(DType::F32)?.to_device(Device::Cpu)?
    };
    let vals = cpu.to_vec::<f32>()?;
    Ok(vals.iter().all(|v| v.is_finite()))
}

#[inline]
fn neg_one_to_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let u = ((v.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0 + 0.5).floor();
    u.clamp(0.0, 255.0) as u8
}
