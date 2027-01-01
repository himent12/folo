//! Spatial codecs mapping RGB pixels (`[0, 1]`) to and from the world model's latent space (`[-1, 1]`),
//! plus deterministic RGB [`Image`] ↔ tensor helpers.

use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_nn::Module;

use crate::error::{Result, WorldError, check_pos_usize};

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

    /// Encode RGB pixels `[B, 3, H, W]` already normalized to `[-1, 1]` into latents
    /// `[B, C_z, H / s, W / s]`.
    ///
    /// Codecs whose encoder consumes `[-1, 1]` pixels natively (such as [`crate::WorldVae`] and
    /// [`PixelIdentityCodec`]) override this to skip the redundant `[-1, 1] -> [0, 1] -> [-1, 1]`
    /// rescaling round-trip.
    fn encode_neg_one(&self, pixels_neg_one: &Tensor) -> Result<Tensor> {
        let pixels_01 = pixels_neg_one.add_scalar(1.0)?.mul_scalar(0.5)?;
        self.encode(&pixels_01)
    }

    /// Decode latents `[B, C_z, H / s, W / s]` back into RGB pixels `[B, 3, H, W]` in `[0, 1]`.
    fn decode(&self, latents: &Tensor) -> Result<Tensor>;

    /// Decode latents `[B, C_z, H / s, W / s]` directly into RGB pixels `[B, 3, H, W]` in `[-1, 1]`.
    ///
    /// Codecs whose decoder produces `[-1, 1]` pixels natively (such as [`crate::WorldVae`] and
    /// [`PixelIdentityCodec`]) override this to skip the redundant `[-1, 1] -> [0, 1] -> [-1, 1]`
    /// rescaling round-trip.
    fn decode_neg_one(&self, latents: &Tensor) -> Result<Tensor> {
        Ok(self.decode(latents)?.mul_scalar(2.0)?.sub_scalar(1.0)?)
    }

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

fn check_rgb_4d(t: &Tensor, op: &str) -> Result<()> {
    invalid_if!(
        !t.dtype().is_float(),
        "PixelIdentityCodec::{op}: expected float tensor, got {:?}",
        t.dtype()
    );
    let (_, c, _, _) = expect_dims!(t, dims4, "PixelIdentityCodec::{op}: expected [B, 3, H, W]")?;
    invalid_if!(c != 3, "PixelIdentityCodec::{op}: expected 3 channels, got {c}");
    Ok(())
}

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
        check_rgb_4d(pixels, "encode")?;
        Ok(pixels.mul_scalar(2.0)?.sub_scalar(1.0)?)
    }

    fn encode_neg_one(&self, pixels_neg_one: &Tensor) -> Result<Tensor> {
        check_rgb_4d(pixels_neg_one, "encode_neg_one")?;
        Ok(pixels_neg_one.clone())
    }

    fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        check_rgb_4d(latents, "decode")?;
        Ok(latents.clamp(-1.0, 1.0)?.add_scalar(1.0)?.mul_scalar(0.5)?)
    }

    fn decode_neg_one(&self, latents: &Tensor) -> Result<Tensor> {
        check_rgb_4d(latents, "decode_neg_one")?;
        Ok(latents.clamp(-1.0, 1.0)?)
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

#[inline]
pub(crate) fn to_device_if_needed(t: Tensor, device: Device) -> Result<Tensor> {
    Ok(if t.device() == device { t } else { t.to_device(device)? })
}

#[inline]
pub(crate) fn to_device_dtype(mut t: Tensor, device: Device, dtype: DType) -> Result<Tensor> {
    if t.dtype() != dtype {
        t = t.to_dtype(dtype)?;
    }
    to_device_if_needed(t, device)
}

#[inline]
pub(crate) fn tensor_to_cpu_f32(t: &Tensor) -> Result<Vec<f32>> {
    let f32_t = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32)? };
    Ok(f32_t.to_vec::<f32>()?)
}

/// [`tensor_to_cpu_f32`] for tensors that share a device, with one wait for all of them.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn tensors_to_cpu_f32(tensors: &[&Tensor]) -> Result<Vec<Vec<f32>>> {
    let Some(ctx) = tensors.first().and_then(|t| folo_gpu::context_for(t.device())) else {
        return tensors.iter().map(|t| tensor_to_cpu_f32(t)).collect();
    };
    let tensors = tensors.iter().map(|t| t.to_dtype(DType::F32)).collect::<folo_core::Result<Vec<_>>>()?;
    let host = folo_gpu::download_many(&ctx, &tensors.iter().collect::<Vec<_>>())?;
    host.iter().map(|t| Ok(t.to_vec::<f32>()?)).collect()
}

/// Move `m` to `(dtype, device)` when any tensor differs from the target dtype or device.
pub(crate) fn move_module_to(m: &mut dyn Module, dt: DType, dev: Device) -> Result<()> {
    let tensors = m.named_tensors();
    if tensors.iter().any(|t| t.tensor.dtype() != dt) {
        m.to_dtype(dt)?;
    }
    if tensors.iter().any(|t| t.tensor.device() != dev) {
        m.to_device(dev)?;
    }
    Ok(())
}

/// Construct a module via `build` and move it to `(dtype, device)`.
pub(crate) fn clone_module_structure<M: Module>(
    build: impl FnOnce() -> Result<M>,
    dtype: DType,
    device: Device,
) -> Result<M> {
    let mut copy = build()?;
    move_module_to(&mut copy, dtype, device)?;
    Ok(copy)
}

/// Deep-copy all named parameter/buffer tensors from `src` into `dst` under `no_grad()`.
pub(crate) fn copy_module_weights(dst: &dyn Module, src: &dyn Module) -> Result<()> {
    let _g = no_grad();
    for (d, s) in dst.named_tensors().iter().zip(src.named_tensors()) {
        d.tensor.copy_from(&s.tensor)?;
    }
    Ok(())
}

#[inline]
fn pack_rgb_neg_one(rgb: &[u8], dst: &mut [f32], plane: usize) {
    let (r, rest) = dst.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    for (idx, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        r[idx] = U8_TO_NEG_ONE_ONE[px[0] as usize];
        g[idx] = U8_TO_NEG_ONE_ONE[px[1] as usize];
        b[idx] = U8_TO_NEG_ONE_ONE[px[2] as usize];
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub(crate) fn unpack_rgb24_to_chw_01(rgb: &[u8], w: usize, h: usize, flip_lr: bool, dst: &mut [f32]) {
    let plane = w * h;
    let (r, rest) = dst.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    let inv255 = 1.0f32 / 255.0;
    if !flip_lr {
        for (idx, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
            r[idx] = f32::from(px[0]) * inv255;
            g[idx] = f32::from(px[1]) * inv255;
            b[idx] = f32::from(px[2]) * inv255;
        }
    } else {
        for y in 0..h {
            let row_src = &rgb[y * w * 3..(y + 1) * w * 3];
            let row_off = y * w;
            for x in 0..w {
                let dx = w - 1 - x;
                let px = &row_src[x * 3..x * 3 + 3];
                r[row_off + dx] = f32::from(px[0]) * inv255;
                g[row_off + dx] = f32::from(px[1]) * inv255;
                b[row_off + dx] = f32::from(px[2]) * inv255;
            }
        }
    }
}

#[inline]
fn checked_dims_prod(dims: &[usize], op: &str, kind: &str) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| WorldError::Invalid(format!("{op}: {kind} overflow")))
}

/// Compute the number of RGB components in one frame, rejecting dimension overflow.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn checked_rgb_frame_elems(size: [u32; 2], op: &str) -> Result<usize> {
    checked_dims_prod(&[size[0] as usize, size[1] as usize, 3], op, "RGB frame size")
}

/// Compute the number of latent components in one frame, rejecting dimension overflow.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn checked_latent_frame_elems(c: usize, h: usize, w: usize, op: &str) -> Result<usize> {
    checked_dims_prod(&[c, h, w], op, "latent frame size")
}

/// Up to `N` scalar tensors read back together. CPU scalars are read immediately. Device scalars stay
/// packed in one device tensor until [`Self::finish`], so more work can be queued before waiting.
#[derive(Debug, Clone)]
pub(crate) enum PackedScalars<const N: usize> {
    /// Values already on the host.
    Host([f32; N]),
    /// The present scalars in slot order, and which slots they fill.
    Device { packed: Tensor, present: [bool; N] },
}

impl<const N: usize> PackedScalars<N> {
    /// Detach and pack `slots`. A missing scalar reads back as `0.0`.
    pub(crate) fn new(slots: [Option<&Tensor>; N]) -> Result<Self> {
        let parts =
            slots.iter().flatten().map(|t| Ok(t.detach().reshape([1])?)).collect::<Result<Vec<Tensor>>>()?;
        if parts.is_empty() {
            return Ok(Self::Host([0.0; N]));
        }
        let packed = folo_core::with_autocast(false, || Tensor::cat(&parts, 0))?;
        let on_host = packed.device().is_cpu();
        let pending = Self::Device { packed, present: slots.map(|t| t.is_some()) };
        if on_host { Ok(Self::Host(pending.finish()?)) } else { Ok(pending) }
    }

    /// The values, when they are already on the host.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn host(&self) -> Option<&[f32; N]> {
        match self {
            Self::Host(values) => Some(values),
            Self::Device { .. } => None,
        }
    }

    /// The packed device tensor that still has to be read back.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn device_tensor(&self) -> Option<&Tensor> {
        match self {
            Self::Host(_) => None,
            Self::Device { packed, .. } => Some(packed),
        }
    }

    /// Spread the contents of [`Self::device_tensor`] over the slots.
    pub(crate) fn unpack(&self, packed: &[f32]) -> [f32; N] {
        match self {
            Self::Host(values) => *values,
            Self::Device { present, .. } => {
                let mut rest = packed.iter();
                present.map(|p| if p { *rest.next().expect("one value per present scalar") } else { 0.0 })
            }
        }
    }

    /// Wait for the values.
    pub(crate) fn finish(self) -> Result<[f32; N]> {
        match &self {
            Self::Host(values) => Ok(*values),
            Self::Device { packed, .. } => Ok(self.unpack(&packed.to_device(Device::Cpu)?.to_vec::<f32>()?)),
        }
    }
}

/// Check both element-count overflow and the byte limit of a contiguous f32 vector.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn frame_capacity(count: usize, elems: usize, what: impl std::fmt::Display) -> Result<usize> {
    count
        .checked_mul(elems)
        .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
        .ok_or_else(|| WorldError::Invalid(format!("{what} overflow")))
}

/// Load and resize a frame range, optionally packing a horizontally flipped copy.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn unpack_dataset_rgb_chunk(
    ds: &dyn folo_data::world::WorldDataset,
    ep: usize,
    range: std::ops::Range<usize>,
    target_size: [u32; 2],
    rgb_elems: usize,
    op: &str,
    include_flipped: bool,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let [w, h] = target_size;
    let elements = frame_capacity(range.len(), rgb_elems, format_args!("{op}: RGB chunk size"))?;
    let mut rgb_buf = vec![0.0f32; elements];
    let mut flip_buf = if include_flipped { vec![0.0f32; elements] } else { Vec::new() };
    let mut flipped = flip_buf.chunks_exact_mut(rgb_elems);
    let jobs = range.zip(rgb_buf.chunks_exact_mut(rgb_elems)).map(|(fi, dst)| (fi, dst, flipped.next()));
    decode_in_parallel(jobs.collect(), |(fi, dst, flipped)| {
        with_dataset_rgb24(ds, ep, fi, target_size, op, |rgb| {
            unpack_rgb24_to_chw_01(rgb, w as usize, h as usize, false, dst);
            if let Some(flipped) = flipped {
                unpack_rgb24_to_chw_01(rgb, w as usize, h as usize, true, flipped);
            }
        })
    })?;
    Ok((rgb_buf, flip_buf))
}

/// Run one decoding job per frame on the CPU pool. Returns the error of the first failing frame.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn decode_in_parallel<J: Send>(
    jobs: Vec<J>,
    decode: impl Fn(J) -> Result<()> + Sync,
) -> Result<()> {
    use rayon::prelude::*;

    if jobs.len() < 2 {
        return jobs.into_iter().try_for_each(decode);
    }
    let done: Vec<Result<()>> =
        folo_core::cpu::in_pool(|| jobs.into_par_iter().with_max_len(1).map(&decode).collect());
    done.into_iter().collect()
}

/// Reads tensors back in order as `f32`, each with a tag, while the GPU already computes the next ones.
/// Only a few are in flight, which bounds the memory of the queued work. CPU tensors skip the queue once it is empty.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct ReadbackQueue<T, F: FnMut(T, Vec<f32>) -> Result<()>> {
    pending: std::collections::VecDeque<(T, folo_gpu::DeferredDownload)>,
    sink: F,
}

#[cfg(not(target_arch = "wasm32"))]
impl<T, F: FnMut(T, Vec<f32>) -> Result<()>> ReadbackQueue<T, F> {
    const MAX_IN_FLIGHT: usize = 3;

    /// `sink` receives every tag with its values, in the order they were pushed.
    pub(crate) fn new(sink: F) -> Self {
        Self { pending: Default::default(), sink }
    }

    pub(crate) fn push(&mut self, tag: T, t: &Tensor) -> Result<()> {
        let Some(ctx) = folo_gpu::context_for(t.device()) else {
            self.drain()?;
            return (self.sink)(tag, tensor_to_cpu_f32(t)?);
        };
        if self.pending.len() == Self::MAX_IN_FLIGHT {
            self.receive()?;
        }
        let t = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32)? };
        self.pending.push_back((tag, folo_gpu::download_deferred(&ctx, &t)?));
        Ok(())
    }

    /// Deliver everything still in flight.
    pub(crate) fn finish(mut self) -> Result<()> {
        self.drain()
    }

    fn drain(&mut self) -> Result<()> {
        while !self.pending.is_empty() {
            self.receive()?;
        }
        Ok(())
    }

    fn receive(&mut self) -> Result<()> {
        let (tag, download) = self.pending.pop_front().expect("a pending download");
        (self.sink)(tag, download.finish()?.to_vec::<f32>()?)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn with_dataset_rgb24(
    ds: &dyn folo_data::world::WorldDataset,
    ep: usize,
    fi: usize,
    target_size: [u32; 2],
    op: &str,
    f: impl FnOnce(&[u8]),
) -> Result<()> {
    let expected_bytes = (target_size[0] as usize) * (target_size[1] as usize) * 3;
    if ds.episode_resolution(ep) == target_size
        && let Some(raw) = ds.get_raw_rgb24(ep, fi)
        && raw.len() == expected_bytes
    {
        f(raw);
        return Ok(());
    }
    let raw = ds.get_frame(ep, fi)?;
    let img = if [raw.width, raw.height] == target_size {
        raw
    } else {
        folo_data::world::resize_frame(&raw, target_size, folo_data::world::ResizeMode::default())
    };
    invalid_if!(
        img.data.len() != expected_bytes,
        "{op}: frame ({ep}, {fi}) RGB length {} != expected {expected_bytes}",
        img.data.len()
    );
    f(&img.data);
    Ok(())
}

/// Convert an interleaved RGB [`Image`] into planar `[1, 3, H, W]` `f32` values in `[-1.0, 1.0]`.
pub fn image_to_neg_one_tensor(img: &Image, device: Device, dtype: DType) -> Result<Tensor> {
    let (w, h) = (img.width as usize, img.height as usize);
    let plane = w * h;
    invalid_if!(
        img.data.len() != plane * 3,
        "image buffer length {} does not match {}x{}x3",
        img.data.len(),
        w,
        h
    );
    // Dropping the tensor puts its buffer into the cache. It has to come from there, or the cache grows with
    // every picture.
    let mut planar = folo_core::cpu::take_buffer(3 * plane);
    pack_rgb_neg_one(&img.data, &mut planar, plane);
    to_device_dtype(Tensor::from_vec(planar, [1, 3, h, w])?, device, dtype)
}

fn pack_episode_context(
    frames: &[Image],
    context_len: usize,
    expected_size: [u32; 2],
    branch_idx: Option<usize>,
    ep_dst: &mut [f32],
) -> Result<()> {
    if frames.is_empty() {
        return Err(WorldError::Invalid(match branch_idx {
            Some(i) => format!("context frames for branch {i} cannot be empty"),
            None => "context frames cannot be empty".into(),
        }));
    }
    let [ew, eh] = expected_size;
    let plane = (ew as usize) * (eh as usize);
    let frame_elems = 3 * plane;
    let pad = context_len.saturating_sub(frames.len());
    let src_start = frames.len().saturating_sub(context_len);
    for slot in 0..context_len {
        let img = if slot < pad { &frames[0] } else { &frames[src_start + (slot - pad)] };
        let ctx = || branch_idx.map_or(String::new(), |i| format!(" of branch {i}"));
        invalid_if!(
            img.width != ew || img.height != eh,
            "context frame {slot}{} has resolution {}x{}, expected {ew}x{eh}",
            ctx(),
            img.width,
            img.height
        );
        invalid_if!(
            img.data.len() != frame_elems,
            "context frame {slot}{} buffer length {} does not match {ew}x{eh}x3",
            ctx(),
            img.data.len()
        );
        pack_rgb_neg_one(&img.data, &mut ep_dst[slot * frame_elems..(slot + 1) * frame_elems], plane);
    }
    Ok(())
}

fn pack_context_episodes(
    episodes: &[&[Image]],
    context_len: usize,
    expected_size: [u32; 2],
    device: Device,
    dtype: DType,
    batched: bool,
) -> Result<Tensor> {
    invalid_if!(episodes.is_empty(), "context episode batch cannot be empty");
    for (ep_idx, frames) in episodes.iter().enumerate() {
        invalid_if!(
            frames.is_empty(),
            "{}",
            if batched {
                format!("context frames for branch {ep_idx} cannot be empty")
            } else {
                "context frames cannot be empty".into()
            }
        );
    }
    check_pos_usize(context_len, "context_len")?;
    let b = episodes.len();
    let label = if batched { "context batch tensor" } else { "context tensor" };
    let [w, h] = expected_size;
    let ep_elems = checked_dims_prod(
        &[context_len, 3, w as usize, h as usize],
        label,
        &format!("[3*{context_len}, {h}, {w}]"),
    )?;
    let total_elems =
        checked_dims_prod(&[b, ep_elems], label, &format!("[{b}, {}, {h}, {w}]", 3 * context_len))?;
    let mut buf = folo_core::cpu::take_buffer(total_elems); // as in image_to_neg_one_tensor
    for (ep_idx, frames) in episodes.iter().enumerate() {
        let ep_dst = &mut buf[ep_idx * ep_elems..(ep_idx + 1) * ep_elems];
        pack_episode_context(frames, context_len, expected_size, batched.then_some(ep_idx), ep_dst)?;
    }
    to_device_dtype(Tensor::from_vec(buf, [b, 3 * context_len, h as usize, w as usize])?, device, dtype)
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
    pack_context_episodes(&[frames], context_len, expected_size, device, dtype, false)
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
    pack_context_episodes(episodes, context_len, expected_size, device, dtype, true)
}

pub(crate) fn decode_neg_one_plane(vals: &[f32], h: usize, w: usize, check_finite: bool) -> (bool, Image) {
    let plane = h * w;
    let (r, rest) = vals.split_at(plane);
    let (g, b) = rest.split_at(plane);
    let mut rgb = vec![0u8; 3 * plane];
    let mut finite = true;
    for i in 0..plane {
        let (rv, gv, bv) = (r[i], g[i], b[i]);
        if check_finite && finite && (!rv.is_finite() || !gv.is_finite() || !bv.is_finite()) {
            finite = false;
        }
        rgb[i * 3] = neg_one_to_u8(rv);
        rgb[i * 3 + 1] = neg_one_to_u8(gv);
        rgb[i * 3 + 2] = neg_one_to_u8(bv);
    }
    (finite, Image { width: w as u32, height: h as u32, data: rgb })
}

fn decode_neg_one_frame(frame: &Tensor, op: &str, require_finite: bool) -> Result<Option<Image>> {
    let (h, w) = match frame.dims() {
        [1, 3, h, w] | [3, h, w] => (*h, *w),
        dims => {
            return Err(WorldError::Invalid(format!(
                "{op}: expected [1, 3, H, W] or [3, H, W], got {dims:?}"
            )));
        }
    };
    let vals = tensor_to_cpu_f32(frame)?;
    if require_finite && !vals.iter().all(|v| v.is_finite()) {
        return Ok(None);
    }
    Ok(Some(decode_neg_one_plane(&vals, h, w, false).1))
}

/// Convert a `[1, 3, H, W]` (or `[3, H, W]`) tensor in `[-1.0, 1.0]` back to an RGB [`Image`].
pub fn neg_one_tensor_to_image(frame: &Tensor) -> Result<Image> {
    Ok(decode_neg_one_frame(frame, "neg_one_tensor_to_image", false)?.expect("unchecked"))
}

/// Convert a `[1, 3, H, W]` or `[3, H, W]` tensor in `[-1.0, 1.0]` to an RGB [`Image`], returning
/// `Ok(None)` if any value in `frame` is non-finite (`NaN` or `±inf`).
pub fn neg_one_tensor_to_image_checked(frame: &Tensor) -> Result<Option<Image>> {
    decode_neg_one_frame(frame, "neg_one_tensor_to_image_checked", true)
}

/// Return `true` iff every element in `tensor` is finite (`!NaN && !Inf`).
pub fn tensor_all_finite(tensor: &Tensor) -> Result<bool> {
    Ok(tensor_to_cpu_f32(tensor)?.iter().all(|v| v.is_finite()))
}

/// Convert planar `[3, H, W]` `f32` pixels in `[-1.0, 1.0]` to tight RGBA `[R, G, B, 255]` bytes,
/// matching [`neg_one_tensor_to_image`] bit for bit on the RGB channels.
#[doc(hidden)]
pub fn neg_one_planar_to_rgba(planar: &[f32], width: u32, height: u32) -> Result<Vec<u8>> {
    let plane = checked_dims_prod(
        &[width as usize, height as usize],
        "frame dimensions",
        &format!("{width}x{height}"),
    )?;
    let expected = checked_dims_prod(&[plane, 3], "frame element count", &format!("{width}x{height}x3"))?;
    invalid_if!(
        planar.len() != expected,
        "expected {expected} planar frame values for {width}x{height}, got {}",
        planar.len()
    );
    let (r, rest) = planar.split_at(plane);
    let (g, b) = rest.split_at(plane);
    let mut rgba = vec![255u8; plane * 4];
    for (i, px) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        px[0] = neg_one_to_u8(r[i]);
        px[1] = neg_one_to_u8(g[i]);
        px[2] = neg_one_to_u8(b[i]);
    }
    Ok(rgba)
}

#[inline]
fn neg_one_to_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    ((v.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn readback_queue_delivers_every_tensor_in_order_and_stops_at_a_sink_error() {
        let gpu = folo_gpu::GpuContext::shared()
            .ok()
            .filter(|c| c.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok())
            .and_then(|_| folo_gpu::init().ok());
        for dev in std::iter::once(Device::Cpu).chain(gpu) {
            let tensor = |i: usize| {
                let t = Tensor::full([i + 1], i as f32).to_device(dev).unwrap();
                if i.is_multiple_of(2) { t } else { t.to_dtype(DType::F16).unwrap() }
            };
            let mut got = Vec::new();
            let mut queue = ReadbackQueue::new(|tag: usize, values: Vec<f32>| {
                got.push((tag, values));
                Ok(())
            });
            (0..8).for_each(|i| queue.push(i, &tensor(i)).unwrap());
            queue.finish().unwrap();
            assert_eq!(got, (0..8).map(|i| (i, vec![i as f32; i + 1])).collect::<Vec<_>>(), "{dev:?}");

            // CPU tensors between device tensors wait for their turn.
            let mut got = Vec::new();
            let mut queue = ReadbackQueue::new(|tag: usize, _: Vec<f32>| {
                got.push(tag);
                Ok(())
            });
            for i in 0..6 {
                let t = if i % 3 == 2 { tensor(i).to_device(Device::Cpu).unwrap() } else { tensor(i) };
                queue.push(i, &t).unwrap();
            }
            queue.finish().unwrap();
            assert_eq!(got, [0, 1, 2, 3, 4, 5], "{dev:?}");

            let mut queue = ReadbackQueue::new(|tag: usize, _: Vec<f32>| {
                invalid_if!(tag == 1, "bad tensor");
                Ok(())
            });
            let pushed: Result<()> = (0..3).try_for_each(|i| queue.push(i, &tensor(i)));
            assert!(pushed.and_then(|()| queue.finish()).is_err(), "{dev:?}");
        }
    }

    #[test]
    fn parallel_decoding_fills_every_frame_and_reports_the_first_failure() {
        let mut out = vec![0usize; 64];
        decode_in_parallel(out.iter_mut().enumerate().collect(), |(i, slot)| {
            *slot = i + 1;
            Ok(())
        })
        .unwrap();
        assert!(out.iter().enumerate().all(|(i, &v)| v == i + 1));
        for _ in 0..8 {
            let err = decode_in_parallel((0..64).collect(), |i: usize| {
                invalid_if!(i % 20 == 7, "frame {i}");
                Ok(())
            })
            .unwrap_err();
            assert!(err.to_string().contains("frame 7"), "{err}");
        }
        decode_in_parallel(Vec::<usize>::new(), |_| unreachable!()).unwrap();
    }
}
