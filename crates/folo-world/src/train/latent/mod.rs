//! Pre-encoded latent episode cache ([`LatentEpisodeCache`]) and deterministic latent sequence
//! loader for training latent-space [`crate::FlowWorldModel`]s against a frozen [`WorldVae`].
//!
//! All training episodes are encoded once up front in batched `no_grad` passes on the VAE's device
//! (optionally also pre-encoding horizontally flipped frames when `augment.flip_lr > 0`), so epochs
//! slice compact host `f32` latent tensors directly without re-running `WorldVae::encode`.

mod cache;
mod loader;

use folo_core::no_grad;
use folo_nn::Module;

use crate::codec::{SpatialCodec, tensors_to_cpu_f32};
use crate::config::WorldModelConfig;
use crate::error::Result;
use crate::vae::WorldVae;

pub use cache::{CachedLatentEpisode, LatentEpisodeCache};
pub use loader::{LatentEpochIter, LatentLoaderConfig, LatentSequenceLoader, validate_sidecar_episodes};

/// Default maximum minibatch size used when pre-encoding episodes through a frozen [`WorldVae`].
pub const DEFAULT_LATENT_ENCODE_BATCH: usize = 32;

/// Conservative per-binding GPU buffer budget (64 MiB — half of WebGPU/Vulkan's minimum 128 MiB
/// `max_storage_buffer_binding_size`) used by [`auto_latent_encode_batch`].
const GPU_ENCODE_BINDING_BUDGET_BYTES: usize = 64 * 1024 * 1024;

/// Compute a deterministic 64-bit FNV-1a fingerprint covering a [`WorldVae`]'s configuration
/// (including `latent_scale`, `downsample`, `latent_channels`, and `base_channels`) and all
/// parameter values so mismatched VAEs or recalibrated scales are rejected on cache reuse and resume.
pub fn vae_fingerprint(vae: &WorldVae) -> Result<u64> {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = FNV_OFFSET;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
    };

    let cfg = vae.config();
    feed(&(cfg.downsample as u64).to_le_bytes());
    feed(&(cfg.latent_channels as u64).to_le_bytes());
    feed(&(cfg.base_channels as u64).to_le_bytes());
    feed(&(cfg.groups as u64).to_le_bytes());
    feed(&cfg.latent_scale.to_bits().to_le_bytes());

    let _ng = no_grad();
    let named = vae.named_tensors();
    let values = tensors_to_cpu_f32(&named.iter().map(|nt| &nt.tensor).collect::<Vec<_>>())?;
    for (nt, vals) in named.iter().zip(values) {
        feed(nt.name.as_bytes());
        feed(&[0xff]);
        feed(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            feed(&v.to_bits().to_le_bytes());
        }
    }
    Ok(h)
}

/// Choose a safe automatic VAE pre-encoding batch size in `1..=DEFAULT_LATENT_ENCODE_BATCH` whose
/// peak encoder stem buffer (`batch * base_channels * H * W * 4`) stays within `max_buffer_bytes`.
pub(super) fn auto_latent_encode_batch_for_budget(
    base_channels: usize,
    image_size: [u32; 2],
    max_buffer_bytes: usize,
) -> usize {
    let per_frame_bytes = base_channels
        .max(1)
        .saturating_mul(image_size[0].max(1) as usize)
        .saturating_mul(image_size[1].max(1) as usize)
        .saturating_mul(size_of::<f32>());
    if per_frame_bytes == 0 {
        return DEFAULT_LATENT_ENCODE_BATCH;
    }
    (max_buffer_bytes / per_frame_bytes).clamp(1, DEFAULT_LATENT_ENCODE_BATCH)
}

/// Choose a safe automatic VAE pre-encoding batch size for `vae` and `image_size`.
pub fn auto_latent_encode_batch(vae: &WorldVae, image_size: [u32; 2]) -> usize {
    auto_latent_encode_batch_for_budget(
        vae.config().base_channels,
        image_size,
        GPU_ENCODE_BINDING_BUDGET_BYTES,
    )
}

/// Validate that a latent-space [`WorldModelConfig`] and [`WorldVae`] are shape-compatible.
pub(super) fn validate_latent_vae_compat(model_cfg: &WorldModelConfig, vae: &WorldVae) -> Result<()> {
    invalid_if!(
        !model_cfg.latent_space,
        "WorldTrainer::new_latent requires model.latent_space = true (use with_latent_channels or with_latent_space(true))"
    );
    invalid_if!(
        model_cfg.latent_channels != vae.latent_channels(),
        "WorldTrainer::new_latent: model.latent_channels ({}) != WorldVae latent_channels ({})",
        model_cfg.latent_channels,
        vae.latent_channels()
    );
    let ds = vae.spatial_downsample();
    let [w, h] = model_cfg.image_size;
    invalid_if!(
        !(w as usize).is_multiple_of(ds) || !(h as usize).is_multiple_of(ds),
        "WorldTrainer::new_latent: image_size [{w}, {h}] must be divisible by WorldVae downsample {ds}"
    );
    let (lw, lh) = ((w as usize) / ds, (h as usize) / ds);
    invalid_if!(
        lw < 8 || lh < 8 || !lw.is_multiple_of(8) || !lh.is_multiple_of(8),
        "WorldTrainer::new_latent: latent spatial size {lw}x{lh} (from {w}x{h} / {ds}) must be >= 8 and divisible by 8"
    );
    Ok(())
}

/// Validate that a pre-built [`LatentEpisodeCache`] matches `model_cfg`, `vae`, and flip requirements.
pub(super) fn validate_latent_cache_compat(
    model_cfg: &WorldModelConfig,
    vae: &WorldVae,
    cache: &LatentEpisodeCache,
    need_flipped: bool,
) -> Result<()> {
    invalid_if!(cache.is_empty(), "LatentEpisodeCache has zero episodes");
    invalid_if!(
        cache.image_size() != model_cfg.image_size,
        "LatentEpisodeCache image_size != model.image_size"
    );
    invalid_if!(
        cache.latent_channels() != vae.latent_channels(),
        "LatentEpisodeCache latent_channels != WorldVae latent_channels"
    );
    invalid_if!(
        cache.downsample() != vae.spatial_downsample(),
        "LatentEpisodeCache downsample != WorldVae downsample"
    );
    invalid_if!(
        cache.latent_scale().to_bits() != vae.config().latent_scale.to_bits(),
        "LatentEpisodeCache latent_scale != WorldVae latent_scale"
    );
    invalid_if!(
        cache.vae_fingerprint() != vae_fingerprint(vae)?,
        "LatentEpisodeCache was built with a different WorldVae (config or weights fingerprint mismatch)"
    );
    invalid_if!(
        need_flipped && !cache.has_flipped(),
        "LatentEpisodeCache was built without flipped latents, but augment.flip_lr > 0"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::tensor_to_cpu_f32;
    use crate::vae::WorldVaeConfig;
    use folo_core::{DType, Device, rng::Rng};

    #[test]
    fn fingerprint_covers_every_value_in_order_on_every_device() {
        let gpu = folo_gpu::GpuContext::shared()
            .ok()
            .filter(|c| c.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok())
            .and_then(|_| folo_gpu::init().ok());
        let cfg = WorldVaeConfig::new(4, 4).with_base_channels(8);
        for dtype in [DType::F32, DType::F16] {
            let mut vae = WorldVae::new(cfg.clone(), &mut Rng::seed(3)).unwrap();
            vae.to_dtype(dtype).unwrap();
            // The stream of saved checkpoints: header, then per tensor its name, 0xff, length and values.
            let c = vae.config();
            let mut stream = Vec::new();
            for v in [c.downsample, c.latent_channels, c.base_channels, c.groups] {
                stream.extend((v as u64).to_le_bytes());
            }
            stream.extend(c.latent_scale.to_bits().to_le_bytes());
            for nt in vae.named_tensors() {
                let values = tensor_to_cpu_f32(&nt.tensor).unwrap();
                stream.extend(nt.name.as_bytes());
                stream.push(0xff);
                stream.extend((values.len() as u64).to_le_bytes());
                stream.extend(values.iter().flat_map(|v| v.to_bits().to_le_bytes()));
            }
            let want = stream.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
            });
            for dev in std::iter::once(Device::Cpu).chain(gpu) {
                vae.to_device(dev).unwrap();
                assert_eq!(vae_fingerprint(&vae).unwrap(), want, "{dtype} {dev:?}");
            }
        }
    }

    #[test]
    fn auto_encode_batch_fits_128_mib_binding_limit_at_256px() {
        let batch = auto_latent_encode_batch_for_budget(32, [256, 256], GPU_ENCODE_BINDING_BUDGET_BYTES);
        assert!((1..=DEFAULT_LATENT_ENCODE_BATCH).contains(&batch));
        let stem_bytes = batch * 32 * 256 * 256 * size_of::<f32>();
        assert!(
            stem_bytes <= 128 * 1024 * 1024,
            "256px stem buffer {stem_bytes} bytes exceeded 128 MiB binding limit (batch={batch})"
        );
        assert_eq!(batch, 8);
    }
}
