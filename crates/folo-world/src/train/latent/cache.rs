//! Pre-encoded host-memory latent episode cache ([`LatentEpisodeCache`], [`CachedLatentEpisode`]).

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::{ActionSpace, EpisodeTransitions, ResizeMode, WorldDataset, resize_frame};

use super::vae_fingerprint;
use crate::codec::SpatialCodec;
use crate::error::{Result, WorldError};
use crate::vae::WorldVae;

/// One training episode pre-encoded into contiguous host `f32` latents plus transitions.
#[derive(Debug, Clone)]
pub struct CachedLatentEpisode {
    /// Stable episode identifier from the source [`WorldDataset`].
    pub id: String,
    /// Number of frames `N >= 2` in this episode.
    pub num_frames: usize,
    /// Original episode `[width, height]` before resizing to the VAE input resolution.
    pub orig_size: [u32; 2],
    /// Contiguous `[N, C_z, H_z, W_z]` scaled latents produced by [`WorldVae::encode`].
    pub latents: Vec<f32>,
    /// Optional horizontally flipped `[N, C_z, H_z, W_z]` scaled latents pre-encoded when `flip_lr > 0`.
    pub latents_flipped: Option<Vec<f32>>,
    /// Episode transitions (`N - 1` steps: actions, optional rewards, optional dones).
    pub transitions: EpisodeTransitions,
}

impl CachedLatentEpisode {
    /// Borrow the contiguous `[C_z, H_z, W_z]` latent slice for frame `frame_idx`.
    #[inline]
    pub fn frame_slice(&self, frame_idx: usize, frame_elems: usize) -> Option<&[f32]> {
        if frame_idx >= self.num_frames {
            return None;
        }
        let off = frame_idx.checked_mul(frame_elems)?;
        let end = off.checked_add(frame_elems)?;
        self.latents.get(off..end)
    }

    /// Borrow the contiguous horizontally flipped `[C_z, H_z, W_z]` latent slice for frame `frame_idx`.
    #[inline]
    pub fn flipped_frame_slice(&self, frame_idx: usize, frame_elems: usize) -> Option<&[f32]> {
        if frame_idx >= self.num_frames {
            return None;
        }
        let off = frame_idx.checked_mul(frame_elems)?;
        let end = off.checked_add(frame_elems)?;
        self.latents_flipped.as_ref()?.get(off..end)
    }
}

/// Pre-encoded latent episode cache storing every training episode encoded once through a frozen
/// [`WorldVae`] in batched `no_grad` passes on `vae.device()`.
#[derive(Debug, Clone)]
pub struct LatentEpisodeCache {
    pub(super) episodes: Vec<CachedLatentEpisode>,
    pub(super) action_space: ActionSpace,
    pub(super) has_rewards: bool,
    pub(super) has_dones: bool,
    image_size: [u32; 2],
    pub(super) latent_channels: usize,
    pub(super) latent_hw: [usize; 2],
    downsample: usize,
    latent_scale: f32,
    vae_dtype: DType,
    vae_fingerprint: u64,
}

impl LatentEpisodeCache {
    /// Pre-encode every episode of `ds` at `image_size` (`[width, height]`) through frozen `vae`
    /// using chunks of `encode_batch_size` frames on `vae.device()`.
    pub fn build(
        ds: &dyn WorldDataset,
        vae: &WorldVae,
        image_size: [u32; 2],
        encode_batch_size: usize,
    ) -> Result<Self> {
        Self::build_with_flip(ds, vae, image_size, encode_batch_size, false)
    }

    /// Pre-encode every episode of `ds` at `image_size` through frozen `vae`, optionally also
    /// pre-encoding horizontally flipped frames (`include_flipped = true`) so `augment.flip_lr > 0`
    /// uses exact `WorldVae::encode(flip_lr(rgb))` latents.
    pub fn build_with_flip(
        ds: &dyn WorldDataset,
        vae: &WorldVae,
        image_size: [u32; 2],
        encode_batch_size: usize,
        include_flipped: bool,
    ) -> Result<Self> {
        if ds.is_empty() {
            return Err(WorldError::Invalid("LatentEpisodeCache: dataset has zero episodes".into()));
        }
        if encode_batch_size == 0 {
            return Err(WorldError::Invalid("LatentEpisodeCache: encode_batch_size must be >= 1".into()));
        }
        let down = vae.spatial_downsample();
        let c_z = vae.latent_channels();
        let [w, h] = image_size;
        if (w as usize) < down
            || (h as usize) < down
            || !(w as usize).is_multiple_of(down)
            || !(h as usize).is_multiple_of(down)
        {
            return Err(WorldError::Invalid(format!(
                "LatentEpisodeCache: image_size [{w}, {h}] must be >= {down} and divisible by VAE downsample {down}"
            )));
        }
        let hz = (h as usize) / down;
        let wz = (w as usize) / down;
        let frame_elems = c_z
            .checked_mul(hz)
            .and_then(|v| v.checked_mul(wz))
            .ok_or_else(|| WorldError::Invalid("LatentEpisodeCache: latent frame size overflow".into()))?;
        let rgb_hw = (w as usize)
            .checked_mul(h as usize)
            .ok_or_else(|| WorldError::Invalid("LatentEpisodeCache: image_size overflow".into()))?;
        let rgb_frame_bytes = rgb_hw
            .checked_mul(3)
            .ok_or_else(|| WorldError::Invalid("LatentEpisodeCache: RGB frame size overflow".into()))?;

        let device = vae.device();
        let _ng = no_grad();
        let mut episodes = Vec::with_capacity(ds.len());

        for ep in 0..ds.len() {
            let n = ds.episode_len(ep);
            let orig_size = ds.episode_resolution(ep);
            let transitions = ds.get_transitions(ep)?;
            let total_latents = n.checked_mul(frame_elems).ok_or_else(|| {
                WorldError::Invalid("LatentEpisodeCache: episode latent buffer overflow".into())
            })?;
            let mut latents = Vec::with_capacity(total_latents);
            let mut latents_flipped = include_flipped.then(|| Vec::with_capacity(total_latents));

            let mut start = 0usize;
            while start < n {
                let end = (start + encode_batch_size).min(n);
                let chunk_len = end - start;
                let mut rgb_buf = vec![0.0f32; chunk_len * rgb_frame_bytes];
                let mut rgb_flip_buf =
                    if include_flipped { vec![0.0f32; chunk_len * rgb_frame_bytes] } else { Vec::new() };

                for (bi, fi) in (start..end).enumerate() {
                    let owned_resized;
                    let rgb: &[u8] = if orig_size == image_size
                        && let Some(raw) = ds.get_raw_rgb24(ep, fi)
                        && raw.len() == rgb_frame_bytes
                    {
                        raw
                    } else {
                        let img = ds.get_frame(ep, fi)?;
                        owned_resized = resize_frame(&img, image_size, ResizeMode::default());
                        if owned_resized.data.len() != rgb_frame_bytes {
                            return Err(WorldError::Invalid(format!(
                                "LatentEpisodeCache: frame ({ep}, {fi}) RGB length {} != expected {rgb_frame_bytes}",
                                owned_resized.data.len()
                            )));
                        }
                        &owned_resized.data
                    };

                    let dst = &mut rgb_buf[bi * rgb_frame_bytes..(bi + 1) * rgb_frame_bytes];
                    pack_rgb_01(rgb, w as usize, h as usize, false, dst);
                    if include_flipped {
                        let dst_f = &mut rgb_flip_buf[bi * rgb_frame_bytes..(bi + 1) * rgb_frame_bytes];
                        pack_rgb_01(rgb, w as usize, h as usize, true, dst_f);
                    }
                }

                let expected_elems = chunk_len * frame_elems;
                let z_vals = encode_rgb_chunk(
                    vae,
                    rgb_buf,
                    chunk_len,
                    h as usize,
                    w as usize,
                    device,
                    expected_elems,
                )?;
                latents.extend_from_slice(&z_vals);

                if let Some(ref mut flipped_out) = latents_flipped {
                    let zf_vals = encode_rgb_chunk(
                        vae,
                        rgb_flip_buf,
                        chunk_len,
                        h as usize,
                        w as usize,
                        device,
                        expected_elems,
                    )?;
                    flipped_out.extend_from_slice(&zf_vals);
                }

                start = end;
            }

            episodes.push(CachedLatentEpisode {
                id: ds.episode_id(ep).to_string(),
                num_frames: n,
                orig_size,
                latents,
                latents_flipped,
                transitions,
            });
        }

        let vae_fp = vae_fingerprint(vae)?;
        Ok(Self {
            episodes,
            action_space: ds.action_space().clone(),
            has_rewards: ds.has_rewards(),
            has_dones: ds.has_dones(),
            image_size,
            latent_channels: c_z,
            latent_hw: [hz, wz],
            downsample: down,
            latent_scale: vae.config().latent_scale,
            vae_dtype: vae.weight_dtype(),
            vae_fingerprint: vae_fp,
        })
    }

    /// Number of pre-encoded episodes in the cache.
    pub fn len(&self) -> usize {
        self.episodes.len()
    }

    /// True if the cache holds zero episodes.
    pub fn is_empty(&self) -> bool {
        self.episodes.is_empty()
    }

    /// Total number of cached latent frames across all episodes.
    pub fn total_frames(&self) -> usize {
        self.episodes.iter().map(|e| e.num_frames).sum()
    }

    /// Latent channel count `C_z`.
    pub const fn latent_channels(&self) -> usize {
        self.latent_channels
    }

    /// Latent spatial resolution `[H_z, W_z]`.
    pub const fn latent_hw(&self) -> [usize; 2] {
        self.latent_hw
    }

    /// Source RGB `[width, height]` passed to [`WorldVae::encode`].
    pub const fn image_size(&self) -> [u32; 2] {
        self.image_size
    }

    /// Spatial downsampling factor of the [`WorldVae`] used to build this cache.
    pub const fn downsample(&self) -> usize {
        self.downsample
    }

    /// Latent scaling factor of the [`WorldVae`] used to build this cache.
    pub const fn latent_scale(&self) -> f32 {
        self.latent_scale
    }

    /// Weight dtype of the [`WorldVae`] used to encode this cache.
    pub const fn vae_dtype(&self) -> DType {
        self.vae_dtype
    }

    /// Deterministic 64-bit fingerprint of the [`WorldVae`] config and weights used to build this cache.
    pub const fn vae_fingerprint(&self) -> u64 {
        self.vae_fingerprint
    }

    /// True if horizontally flipped latent frames were also pre-encoded.
    pub fn has_flipped(&self) -> bool {
        self.episodes.first().is_some_and(|e| e.latents_flipped.is_some())
    }

    /// Whether cached episodes include reward targets.
    pub const fn has_rewards(&self) -> bool {
        self.has_rewards
    }

    /// Whether cached episodes include terminal (`done`) flags.
    pub const fn has_dones(&self) -> bool {
        self.has_dones
    }

    /// Action space shared by all cached episodes.
    pub fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }

    /// Number of `f32` elements per latent frame (`C_z * H_z * W_z`).
    pub const fn frame_elems(&self) -> usize {
        self.latent_channels * self.latent_hw[0] * self.latent_hw[1]
    }

    /// Borrow cached episode `ep`.
    pub fn episode(&self, ep: usize) -> Option<&CachedLatentEpisode> {
        self.episodes.get(ep)
    }

    /// Borrow the contiguous `[C_z, H_z, W_z]` latent slice for `(ep, frame)`.
    pub fn frame_slice(&self, ep: usize, frame: usize) -> Option<&[f32]> {
        self.episodes.get(ep)?.frame_slice(frame, self.frame_elems())
    }

    /// Borrow the contiguous horizontally flipped `[C_z, H_z, W_z]` latent slice for `(ep, frame)`.
    pub fn flipped_frame_slice(&self, ep: usize, frame: usize) -> Option<&[f32]> {
        self.episodes.get(ep)?.flipped_frame_slice(frame, self.frame_elems())
    }

    /// Materialise cached frame `(ep, frame)` as a `[1, C_z, H_z, W_z]` `F32` tensor on `device`.
    pub fn frame_tensor(&self, ep: usize, frame: usize, device: Device) -> Result<Tensor> {
        let slice = self.frame_slice(ep, frame).ok_or_else(|| {
            WorldError::Invalid(format!(
                "LatentEpisodeCache: frame ({ep}, {frame}) out of bounds (episodes={})",
                self.episodes.len()
            ))
        })?;
        let [hz, wz] = self.latent_hw;
        let t = Tensor::from_slice(slice, [1, self.latent_channels, hz, wz])?;
        Ok(if device.is_cpu() { t } else { t.to_device(device)? })
    }

    /// Total host memory (bytes) occupied by the stored `f32` latent buffers.
    pub fn memory_bytes(&self) -> usize {
        self.episodes
            .iter()
            .map(|e| {
                let base = e.latents.len() * size_of::<f32>();
                let flip = e.latents_flipped.as_ref().map_or(0, |v| v.len() * size_of::<f32>());
                base + flip
            })
            .sum()
    }
}

fn pack_rgb_01(rgb: &[u8], w: usize, h: usize, flip_lr: bool, dst: &mut [f32]) {
    let plane = w * h;
    let (r, rest) = dst.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    let inv255 = 1.0f32 / 255.0;
    for y in 0..h {
        let row_src = &rgb[y * w * 3..(y + 1) * w * 3];
        let row_off = y * w;
        for x in 0..w {
            let dx = if flip_lr { w - 1 - x } else { x };
            let px = &row_src[x * 3..x * 3 + 3];
            r[row_off + dx] = px[0] as f32 * inv255;
            g[row_off + dx] = px[1] as f32 * inv255;
            b[row_off + dx] = px[2] as f32 * inv255;
        }
    }
}

fn encode_rgb_chunk(
    vae: &WorldVae,
    rgb_buf: Vec<f32>,
    batch: usize,
    h: usize,
    w: usize,
    device: Device,
    expected_elems: usize,
) -> Result<Vec<f32>> {
    with_autocast(false, || -> Result<Vec<f32>> {
        let mut t = Tensor::from_vec(rgb_buf, [batch, 3, h, w])?;
        if !device.is_cpu() {
            t = t.to_device(device)?;
        }
        let z = vae.encode(&t)?;
        let z_f32 = if z.dtype() == DType::F32 { z } else { z.to_dtype(DType::F32)? };
        let z_cpu = if z_f32.device().is_cpu() { z_f32 } else { z_f32.to_device(Device::Cpu)? };
        let vals = z_cpu.to_vec::<f32>()?;
        if vals.len() != expected_elems {
            return Err(WorldError::Invalid(format!(
                "LatentEpisodeCache: WorldVae::encode returned {} elems, expected {expected_elems}",
                vals.len()
            )));
        }
        Ok(vals)
    })
}
