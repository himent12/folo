//! Native compact convolutional VAE ([`WorldVae`]) implementing [`folo_nn::Module`] and
//! [`crate::SpatialCodec`].

use folo_core::rng::Rng;
use folo_core::{DType, Device, NormAct, Tensor, UnaryOp};
use folo_nn::{Conv2d, Conv2dConfig, Forward, GroupNorm, Module, Upsample};

use super::augment::check_vae_spatial_divisible;
use super::config::{VaeUpsample, WorldVaeConfig, validate_latent_scale};
use crate::codec::{SpatialCodec, clone_module_structure, copy_module_weights};
use crate::error::{Result, WorldError};
use crate::model::{fused_ops, match_dtype, match_dtype_into, residual_conv};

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

fn up2x_conv(conv: &Conv2d, x: &Tensor) -> Result<Tensor> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(y) = folo_core::cpu::try_project_up2x(x, &conv.weight, conv.bias.as_ref())? {
        return Ok(y);
    }
    Ok(x.conv2d_up2x(&conv.weight, conv.bias.as_ref())?)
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
        let res = self.skip.as_ref().map(|proj| proj.forward(&x)).transpose()?;
        let mut h = fused_ops::group_norm_film_act(&self.norm1, &x, None, None, NormAct::Gelu)?;
        let res = res.unwrap_or(x);
        h = residual_conv(&self.conv1, &h, None)?;
        h = fused_ops::group_norm_film_act(&self.norm2, &h, None, None, NormAct::Gelu)?;
        let res = match_dtype_into(res, h.dtype())?;
        residual_conv(&self.conv2, &h, Some(&res))
    }
}

folo_nn::impl_module_children!(VaeResBlock => norm1, conv1, norm2, conv2, (opt skip));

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
        match &self.up {
            VaeUpOp::Nearest(u) => {
                // Nearest 2x upsampling replicates every pixel into a uniform 2x2 block, so both
                // GroupNorm+GELU and the pointwise 1x1 skip projection commute algebraically with
                // `Upsample::nearest(2)` (forward and backward). Running them at coarse `[H, W]`
                // cuts their work 4x, keeps the skip coarse across `conv1` + `norm2` (33% lower
                // peak full-res activation footprint), and feeds `conv1` directly into the exact
                // 4-quadrant `conv2d_up2x` kernel (2.25x fewer MACs).
                let res_coarse = self.res.skip.as_ref().map(|proj| proj.forward(&x)).transpose()?;
                let h_coarse =
                    fused_ops::group_norm_film_act(&self.res.norm1, &x, None, None, NormAct::Gelu)?;
                let res_coarse = res_coarse.unwrap_or(x);
                let mut h = up2x_conv(&self.res.conv1, &h_coarse)?;
                drop(h_coarse);
                h = fused_ops::group_norm_film_act(&self.res.norm2, &h, None, None, NormAct::Gelu)?;
                let res = u.forward(&res_coarse)?;
                drop(res_coarse);
                let res = match_dtype_into(res, h.dtype())?;
                residual_conv(&self.res.conv2, &h, Some(&res))
            }
            VaeUpOp::PixelShuffle(conv) => {
                let expanded = conv.forward(&x)?;
                drop(x);
                let up = expanded.pixel_shuffle(2)?;
                self.res.forward_owned(up)
            }
        }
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
        let (stages, groups) = (config.stage_channels(), config.groups);
        let (base_ch, mid_ch) = (stages[0], *stages.last().expect("non-empty VAE stages"));
        let conv3 = |ic, oc, rng: &mut Rng| Conv2d::try_new(Conv2dConfig::new(ic, oc, 3).padding(1), rng);

        let enc_stem = conv3(3, base_ch, rng)?;
        let enc_down = stages
            .windows(2)
            .map(|p| VaeResBlock::new(p[0], p[1], 2, groups, rng))
            .collect::<Result<Vec<_>>>()?;
        let enc_mid = VaeResBlock::new(mid_ch, mid_ch, 1, groups, rng)?;
        let enc_norm = GroupNorm::new(groups.min(mid_ch), mid_ch)?;
        let enc_out = conv3(mid_ch, 2 * config.latent_channels, rng)?;

        let dec_stem = conv3(config.latent_channels, mid_ch, rng)?;
        let dec_mid = VaeResBlock::new(mid_ch, mid_ch, 1, groups, rng)?;
        let dec_up = stages
            .windows(2)
            .rev()
            .map(|p| VaeUpBlock::new(p[1], p[0], groups, config.upsample, rng))
            .collect::<Result<Vec<_>>>()?;
        let dec_norm = GroupNorm::new(groups.min(base_ch), base_ch)?;
        let dec_out = conv3(base_ch, 3, rng)?;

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

    fn validate_rgb_input(&self, rgb: &Tensor, op: &str) -> Result<()> {
        invalid_if!(!rgb.dtype().is_float(), "{op}: expected float tensor, got {:?}", rgb.dtype());
        let (_b, c, h, w) = expect_dims!(rgb, dims4, "{op}: expected [B, 3, H, W]")?;
        invalid_if!(c != 3, "{op}: expected 3 channels, got {c}");
        check_vae_spatial_divisible(h, w, self.config.downsample, op)
    }

    fn encode_trunk_checked(&self, x_neg_one: &Tensor) -> Result<Tensor> {
        let mut h = {
            let x = match_dtype(x_neg_one, self.enc_stem.weight.dtype())?;
            self.enc_stem.forward(&x)?
        };
        for blk in &self.enc_down {
            h = blk.forward_owned(h)?;
        }
        h = self.enc_mid.forward_owned(h)?;
        fused_ops::group_norm_film_act(&self.enc_norm, &h, None, None, NormAct::Gelu)
    }

    fn encode_mu_neg_one_checked(&self, x_neg_one: &Tensor) -> Result<Tensor> {
        let h = self.encode_trunk_checked(x_neg_one)?;
        let c_z = self.config.latent_channels;
        let mu = if !folo_core::is_grad_enabled() {
            // Inference only needs the leading `mu` half of `enc_out`. Narrowing along dim 0 is
            // zero-copy contiguous (`offset == 0`) on CPU and GPU, halving `enc_out` compute and
            // avoiding the post-conv `narrow(1) + contiguous()` copy and unused `logvar` clamp.
            let w_mu = self.enc_out.weight.narrow(0, 0, c_z)?;
            let b_mu = self.enc_out.bias.as_ref().map(|b| b.narrow(0, 0, c_z)).transpose()?;
            h.conv2d_with(&w_mu, b_mu.as_ref(), &self.enc_out.config().params())?
        } else {
            self.enc_out.forward(&h)?.narrow(1, 0, c_z)?.contiguous()?
        };
        drop(h);
        if (self.config.latent_scale - 1.0).abs() > 1e-7 {
            Ok(mu.mul_scalar(self.config.latent_scale)?)
        } else {
            Ok(mu)
        }
    }

    fn unscale_latents(&self, latents: &Tensor) -> Result<Tensor> {
        if (self.config.latent_scale - 1.0).abs() > 1e-7 {
            Ok(latents.mul_scalar(1.0 / self.config.latent_scale)?)
        } else {
            Ok(latents.clone())
        }
    }

    /// Encode RGB frames `[B, 3, H, W]` in `[0, 1]` into posterior `(mu, logvar)`, each of shape
    /// `[B, latent_channels, H / downsample, W / downsample]`.
    ///
    /// `logvar` is clamped to `[-20.0, 10.0]` for numerical stability.
    pub fn encode_dist(&self, rgb_01: &Tensor) -> Result<(Tensor, Tensor)> {
        self.validate_rgb_input(rgb_01, "WorldVae::encode_dist")?;
        let x = rgb_01.mul_scalar(2.0)?.sub_scalar(1.0)?;
        let h = self.encode_trunk_checked(&x)?;
        drop(x);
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
    /// in `[-1, 1]` via smooth differentiable `tanh(x)`.
    pub fn decode_neg_one_unscaled(&self, z: &Tensor) -> Result<Tensor> {
        invalid_if!(!z.dtype().is_float(), "WorldVae::decode: expected float tensor, got {:?}", z.dtype());
        let (_b, c, _hz, _wz) = expect_dims!(
            z,
            dims4,
            "WorldVae::decode: expected [B, {}, H_z, W_z]",
            self.config.latent_channels
        )?;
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
        if !folo_core::is_grad_enabled() {
            Ok(h.conv2d_act(
                &self.dec_out.weight,
                self.dec_out.bias.as_ref(),
                &self.dec_out.config().params(),
                Some(UnaryOp::Tanh),
            )?)
        } else {
            let rgb = self.dec_out.forward(&h)?;
            drop(h);
            Ok(rgb.tanh()?)
        }
    }

    /// Decode an unscaled latent tensor `[B, latent_channels, H_z, W_z]` directly to RGB `[B, 3, H, W]`
    /// in `[0, 1]` via smooth differentiable `(tanh(x) + 1) * 0.5`.
    pub fn decode_unscaled(&self, z: &Tensor) -> Result<Tensor> {
        let mut rgb = self.decode_neg_one_unscaled(z)?;
        rgb = rgb.add_scalar(1.0)?;
        Ok(rgb.mul_scalar(0.5)?)
    }
}

folo_nn::impl_module_children!(WorldVae =>
    ("enc.stem": enc_stem),
    (each "enc.down.": enc_down),
    ("enc.mid": enc_mid), ("enc.norm": enc_norm), ("enc.out": enc_out), ("dec.stem": dec_stem),
    ("dec.mid": dec_mid),
    (each "dec.up.": dec_up),
    ("dec.norm": dec_norm), ("dec.out": dec_out),
);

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
        self.validate_rgb_input(pixels, "WorldVae::encode")?;
        let x = pixels.mul_scalar(2.0)?.sub_scalar(1.0)?;
        self.encode_mu_neg_one_checked(&x)
    }

    fn encode_neg_one(&self, pixels_neg_one: &Tensor) -> Result<Tensor> {
        self.validate_rgb_input(pixels_neg_one, "WorldVae::encode_neg_one")?;
        self.encode_mu_neg_one_checked(pixels_neg_one)
    }

    fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        let z = self.unscale_latents(latents)?;
        self.decode_unscaled(&z)
    }

    fn decode_neg_one(&self, latents: &Tensor) -> Result<Tensor> {
        let z = self.unscale_latents(latents)?;
        self.decode_neg_one_unscaled(&z)
    }
}
