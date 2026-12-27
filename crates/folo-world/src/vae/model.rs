//! Native compact convolutional VAE ([`WorldVae`]) implementing [`folo_nn::Module`] and
//! [`crate::SpatialCodec`].

use folo_core::rng::Rng;
use folo_core::{DType, Device, NormAct, Tensor};
use folo_nn::{Conv2d, Conv2dConfig, Forward, GroupNorm, Module, Upsample};

use super::augment::check_vae_spatial_divisible;
use super::config::{VaeUpsample, WorldVaeConfig, validate_latent_scale};
use crate::codec::{SpatialCodec, clone_module_structure, copy_module_weights};
use crate::error::{Result, WorldError};
use crate::model::{fused_ops, match_dtype, match_dtype_into};

/// Minimum log-variance clamp for numerical stability in `exp(0.5 * logvar)` and KL divergence.
const LOGVAR_MIN: f32 = -20.0;
/// Maximum log-variance clamp for numerical stability in `exp(0.5 * logvar)` and KL divergence.
const LOGVAR_MAX: f32 = 10.0;

/// Pre-activation GroupNorm + GELU residual block supporting optional stride-2 spatial downsampling.
struct VaeResBlock {
    norm1: GroupNorm,
    conv1: Conv2d,
    norm2: GroupNorm,
    conv2: Conv2d,
    skip: Option<Conv2d>,
}

impl VaeResBlock {
    fn new(in_ch: usize, out_ch: usize, stride: usize, groups: usize, rng: &mut Rng) -> Result<Self> {
        let norm1 = GroupNorm::new(groups.min(in_ch), in_ch)?;
        let conv1 = Conv2d::try_new(Conv2dConfig::new(in_ch, out_ch, 3).stride(stride).padding(1), rng)?;
        let norm2 = GroupNorm::new(groups.min(out_ch), out_ch)?;
        let conv2 = Conv2d::try_new(Conv2dConfig::new(out_ch, out_ch, 3).padding(1), rng)?;
        let skip = if stride > 1 {
            // 3×3 stride-2 skip projection covers every input pixel without spatial aliasing.
            Some(Conv2d::try_new(Conv2dConfig::new(in_ch, out_ch, 3).stride(stride).padding(1), rng)?)
        } else if in_ch != out_ch {
            Some(Conv2d::try_new(Conv2dConfig::new(in_ch, out_ch, 1).padding(0), rng)?)
        } else {
            None
        };
        Ok(Self { norm1, conv1, norm2, conv2, skip })
    }

    fn forward_owned(&self, x: Tensor) -> Result<Tensor> {
        let (mut h, res) = match &self.skip {
            Some(proj) => {
                let res = proj.forward(&x)?;
                let h = fused_ops::group_norm_film_act(&self.norm1, &x, None, None, NormAct::Gelu)?;
                drop(x);
                (h, res)
            }
            None => {
                let h = fused_ops::group_norm_film_act(&self.norm1, &x, None, None, NormAct::Gelu)?;
                (h, x)
            }
        };
        h = self.conv1.forward(&h)?;
        h = fused_ops::group_norm_film_act(&self.norm2, &h, None, None, NormAct::Gelu)?;
        h = self.conv2.forward(&h)?;
        let res = match_dtype_into(res, h.dtype())?;
        Ok(h.add(&res)?)
    }
}

impl Module for VaeResBlock {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("norm1", &self.norm1);
        f("conv1", &self.conv1);
        f("norm2", &self.norm2);
        f("conv2", &self.conv2);
        if let Some(skip) = &self.skip {
            f("skip", skip);
        }
    }
}

/// Internal 2× spatial upsampling operator inside [`VaeUpBlock`].
enum VaeUpOp {
    Nearest(Upsample),
    PixelShuffle(Conv2d),
}

/// 2× spatial upsampling (nearest-neighbour or learned sub-pixel `PixelShuffle`) followed by a
/// [`VaeResBlock`].
struct VaeUpBlock {
    up: VaeUpOp,
    res: VaeResBlock,
}

impl VaeUpBlock {
    fn new(in_ch: usize, out_ch: usize, groups: usize, upsample: VaeUpsample, rng: &mut Rng) -> Result<Self> {
        match upsample {
            VaeUpsample::Nearest => {
                let res = VaeResBlock::new(in_ch, out_ch, 1, groups, rng)?;
                Ok(Self { up: VaeUpOp::Nearest(Upsample::nearest(2)), res })
            }
            VaeUpsample::PixelShuffle => {
                let expand_ch = out_ch.checked_mul(4).ok_or_else(|| {
                    WorldError::Invalid("VaeUpBlock: PixelShuffle channel count overflow".into())
                })?;
                let conv = Conv2d::try_new(Conv2dConfig::new(in_ch, expand_ch, 3).padding(1), rng)?;
                let res = VaeResBlock::new(out_ch, out_ch, 1, groups, rng)?;
                Ok(Self { up: VaeUpOp::PixelShuffle(conv), res })
            }
        }
    }

    fn forward_owned(&self, x: Tensor) -> Result<Tensor> {
        let up = match &self.up {
            VaeUpOp::Nearest(u) => {
                let up = u.forward(&x)?;
                drop(x);
                up
            }
            VaeUpOp::PixelShuffle(conv) => {
                let expanded = conv.forward(&x)?;
                drop(x);
                let up = expanded.pixel_shuffle(2)?;
                drop(expanded);
                up
            }
        };
        self.res.forward_owned(up)
    }
}

impl Module for VaeUpBlock {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        if let VaeUpOp::PixelShuffle(conv) = &self.up {
            f("up_conv", conv);
        }
        f("res", &self.res);
    }
}

/// Native compact ResNet-style convolutional VAE implementing [`Module`] and [`SpatialCodec`].
///
/// - **Encoder:** `Conv3x3(3 -> base) -> N stride-2 VaeResBlocks -> mid VaeResBlock -> GroupNorm -> GELU -> Conv3x3(mid -> 2 * C_z)`.
/// - **Decoder:** `Conv3x3(C_z -> mid) -> mid VaeResBlock -> N (Nearest or PixelShuffle 2×)+VaeResBlocks -> GroupNorm -> GELU -> Conv3x3(base -> 3) -> (tanh(x) + 1) / 2`.
///
/// Both [`SpatialCodec::encode`] and [`SpatialCodec::decode`] are deterministic, perform zero host
/// uploads, compile cleanly to `wasm32-unknown-unknown`, and record cleanly inside
/// [`folo_gpu::ForwardPlans::run_many`].
pub struct WorldVae {
    config: WorldVaeConfig,
    enc_stem: Conv2d,
    enc_down: Vec<VaeResBlock>,
    enc_mid: VaeResBlock,
    enc_norm: GroupNorm,
    enc_out: Conv2d,
    dec_stem: Conv2d,
    dec_mid: VaeResBlock,
    dec_up: Vec<VaeUpBlock>,
    dec_norm: GroupNorm,
    dec_out: Conv2d,
}

impl WorldVae {
    /// Construct and validate a new [`WorldVae`] initialised deterministically from `rng`.
    pub fn new(config: WorldVaeConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        let stages = config.stage_channels();
        let groups = config.groups;
        let base_ch = stages[0];
        let mid_ch = *stages.last().expect("non-empty VAE stages");

        let enc_stem = Conv2d::try_new(Conv2dConfig::new(3, base_ch, 3).padding(1), rng)?;
        let mut enc_down = Vec::with_capacity(stages.len() - 1);
        for pair in stages.windows(2) {
            enc_down.push(VaeResBlock::new(pair[0], pair[1], 2, groups, rng)?);
        }
        let enc_mid = VaeResBlock::new(mid_ch, mid_ch, 1, groups, rng)?;
        let enc_norm = GroupNorm::new(groups.min(mid_ch), mid_ch)?;
        let enc_out =
            Conv2d::try_new(Conv2dConfig::new(mid_ch, 2 * config.latent_channels, 3).padding(1), rng)?;

        let dec_stem = Conv2d::try_new(Conv2dConfig::new(config.latent_channels, mid_ch, 3).padding(1), rng)?;
        let dec_mid = VaeResBlock::new(mid_ch, mid_ch, 1, groups, rng)?;
        let mut dec_up = Vec::with_capacity(stages.len() - 1);
        for pair in stages.windows(2).rev() {
            dec_up.push(VaeUpBlock::new(pair[1], pair[0], groups, config.upsample, rng)?);
        }
        let dec_norm = GroupNorm::new(groups.min(base_ch), base_ch)?;
        let dec_out = Conv2d::try_new(Conv2dConfig::new(base_ch, 3, 3).padding(1), rng)?;

        Ok(Self {
            config,
            enc_stem,
            enc_down,
            enc_mid,
            enc_norm,
            enc_out,
            dec_stem,
            dec_mid,
            dec_up,
            dec_norm,
            dec_out,
        })
    }

    /// Borrow the VAE configuration.
    pub fn config(&self) -> &WorldVaeConfig {
        &self.config
    }

    /// Update the runtime latent normalization scale factor (`> 0.0`, invertible).
    pub fn set_latent_scale(&mut self, latent_scale: f32) -> Result<()> {
        validate_latent_scale(latent_scale, "WorldVae::set_latent_scale")?;
        self.config.latent_scale = latent_scale;
        Ok(())
    }

    /// Device on which the VAE parameters reside (`Device::Cpu` if parameterless).
    pub fn device(&self) -> Device {
        self.enc_stem.weight.device()
    }

    /// Floating dtype of the VAE parameters (`F32` or `F16`).
    pub fn weight_dtype(&self) -> DType {
        Module::dtype(self)
    }

    /// Create an independent [`WorldVae`] with the same config, device, and dtype (useful for EMA).
    pub fn clone_structure(&self, seed: u64) -> Result<Self> {
        clone_module_structure(
            || Self::new(self.config.clone(), &mut Rng::seed(seed)),
            self.weight_dtype(),
            self.device(),
        )
    }

    /// Create an independent [`WorldVae`] with identical weights, config, device, and dtype.
    pub fn clone_weights(&self) -> Result<Self> {
        let copy = self.clone_structure(0)?;
        copy_module_weights(&copy, self)?;
        Ok(copy)
    }

    /// Encode RGB frames `[B, 3, H, W]` in `[0, 1]` into posterior `(mu, logvar)`, each of shape
    /// `[B, latent_channels, H / downsample, W / downsample]`.
    ///
    /// `logvar` is clamped to `[-20.0, 10.0]` for numerical stability.
    pub fn encode_dist(&self, rgb_01: &Tensor) -> Result<(Tensor, Tensor)> {
        let (_b, c, h, w) = rgb_01.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "WorldVae::encode_dist: expected [B, 3, H, W], got {:?}",
                rgb_01.dims()
            ))
        })?;
        invalid_if!(c != 3, "WorldVae::encode_dist: expected 3 channels, got {c}");
        check_vae_spatial_divisible(h, w, self.config.downsample, "WorldVae::encode_dist")?;

        let mut h = {
            let x = rgb_01.mul_scalar(2.0)?.sub_scalar(1.0)?;
            let x = match_dtype_into(x, self.enc_stem.weight.dtype())?;
            self.enc_stem.forward(&x)?
        };
        for blk in &self.enc_down {
            h = blk.forward_owned(h)?;
        }
        h = self.enc_mid.forward_owned(h)?;
        h = fused_ops::group_norm_film_act(&self.enc_norm, &h, None, None, NormAct::Gelu)?;
        let stats = self.enc_out.forward(&h)?;
        drop(h);

        let c_z = self.config.latent_channels;
        let mu = stats.narrow(1, 0, c_z)?.contiguous()?;
        let logvar = stats.narrow(1, c_z, c_z)?.clamp(LOGVAR_MIN, LOGVAR_MAX)?;
        Ok((mu, logvar))
    }

    /// Sample `z = mu + exp(0.5 * logvar) * eps` (`eps ~ N(0, I)` generated on-device via Philox).
    pub fn reparameterize(&self, mu: &Tensor, logvar: &Tensor, rng: &mut Rng) -> Result<Tensor> {
        invalid_if!(
            mu.dims() != logvar.dims(),
            "WorldVae::reparameterize: mu {:?} and logvar {:?} shapes differ",
            mu.dims(),
            logvar.dims()
        );
        let std = match_dtype(&logvar.mul_scalar(0.5)?.exp()?, mu.dtype())?;
        let eps = Tensor::randn_on(mu.dims(), 0.0, 1.0, mu.dtype(), mu.device(), rng)?;
        Ok(mu.add(&eps.mul(&std)?)?)
    }

    /// Decode an unscaled latent tensor `[B, latent_channels, H_z, W_z]` directly to RGB `[B, 3, H, W]`
    /// in `[0, 1]` via smooth differentiable `(tanh(x) + 1) * 0.5`.
    pub fn decode_unscaled(&self, z: &Tensor) -> Result<Tensor> {
        let (_b, c, _hz, _wz) = z.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "WorldVae::decode: expected [B, {}, H_z, W_z], got {:?}",
                self.config.latent_channels,
                z.dims()
            ))
        })?;
        invalid_if!(
            c != self.config.latent_channels,
            "WorldVae::decode: expected {} latent channels, got {c}",
            self.config.latent_channels
        );

        let mut h = self.dec_stem.forward(&match_dtype(z, self.dec_stem.weight.dtype())?)?;
        h = self.dec_mid.forward_owned(h)?;
        for up in &self.dec_up {
            h = up.forward_owned(h)?;
        }
        h = fused_ops::group_norm_film_act(&self.dec_norm, &h, None, None, NormAct::Gelu)?;
        let mut rgb = self.dec_out.forward(&h)?;
        drop(h);
        rgb = rgb.tanh()?;
        rgb = rgb.add_scalar(1.0)?;
        Ok(rgb.mul_scalar(0.5)?)
    }
}

impl Module for WorldVae {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("enc.stem", &self.enc_stem);
        for (i, blk) in self.enc_down.iter().enumerate() {
            f(&format!("enc.down.{i}"), blk);
        }
        f("enc.mid", &self.enc_mid);
        f("enc.norm", &self.enc_norm);
        f("enc.out", &self.enc_out);
        f("dec.stem", &self.dec_stem);
        f("dec.mid", &self.dec_mid);
        for (i, blk) in self.dec_up.iter().enumerate() {
            f(&format!("dec.up.{i}"), blk);
        }
        f("dec.norm", &self.dec_norm);
        f("dec.out", &self.dec_out);
    }
}

impl SpatialCodec for WorldVae {
    fn latent_channels(&self) -> usize {
        self.config.latent_channels
    }

    fn spatial_downsample(&self) -> usize {
        self.config.downsample
    }

    fn is_pixel_identity(&self) -> bool {
        false
    }

    fn encode(&self, pixels: &Tensor) -> Result<Tensor> {
        let (mu, _logvar) = self.encode_dist(pixels)?;
        if (self.config.latent_scale - 1.0).abs() > 1e-7 {
            Ok(mu.mul_scalar(self.config.latent_scale)?)
        } else {
            Ok(mu)
        }
    }

    fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        let z = if (self.config.latent_scale - 1.0).abs() > 1e-7 {
            latents.mul_scalar(1.0 / self.config.latent_scale)?
        } else {
            latents.clone()
        };
        self.decode_unscaled(&z)
    }
}
