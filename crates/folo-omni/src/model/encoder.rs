//! Multi-scale GroupNorm + SiLU perception pyramid backbone ([`OmniPerceptionEncoder`]).

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{NormAct, Tensor};
use folo_nn::{Forward, MaxPool2d, Module, RoPE2d};
use folo_world::BottleneckAttnBlock;

use super::ops::{ConvGnSilu, GnResBlock, run_attn_block, run_gn_res_block, spatial_max_safe};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};

/// Compact feature pyramid containing only the levels consumed by [`super::neck::OmniNeck`]
/// (`s2, p3, p4, p5`) plus `scene_vec`, dropping full-res `s0` and half-res `s1` immediately
/// after `down1`/`down2` so GPU buffer pooling and `ForwardPlans` liveness aliasing can reuse
/// the two largest intermediate buffers without keeping them live through the neck.
#[derive(Debug, Clone)]
pub(crate) struct NeckInputs {
    pub s2: Tensor,
    pub p3: Tensor,
    pub p4: Tensor,
    pub p5: Tensor,
    pub scene_vec: Tensor,
}

/// Multi-scale feature pyramid emitted by [`OmniPerceptionEncoder`].
#[derive(Debug, Clone)]
pub struct PerceptionPyramid {
    /// Full-resolution stem features `[B, c0, H, W]` (stride 1).
    pub s0: Tensor,
    /// Half-resolution stage-1 features `[B, c1, H/2, W/2]` (stride 2).
    pub s1: Tensor,
    /// Quarter-resolution stage-2 features `[B, c2, H/4, W/4]` (stride 4; P2 tap for SPD-P2→P3).
    pub s2: Tensor,
    /// P3 detection & dynamics-scale features `[B, c3, H/8, W/8]` (stride 8).
    pub p3: Tensor,
    /// P4 detection-scale features `[B, c4, H/16, W/16]` (stride 16).
    pub p4: Tensor,
    /// P5 global-context features `[B, c5, H/32, W/32]` (stride 32; post-SPPF + 2-D RoPE attention).
    pub p5: Tensor,
    /// Pooled global scene descriptor `[B, 2 * c5]` (`cat[GAP(p5), GMP(p5)]`).
    pub scene_vec: Tensor,
}

/// Lightweight GroupNorm + SiLU Spatial Pyramid Pooling Fast (SPPF) at P5.
pub struct OmniSppf {
    /// Input channel halving projection (`c -> c/2`, 1×1).
    pub cv1: ConvGnSilu,
    /// 5×5 stride-1 padding-2 max pool applied 3 times sequentially.
    pub pool: MaxPool2d,
    /// Output fusion projection (`4 * (c/2) -> c`, 1×1).
    pub cv2: ConvGnSilu,
}

impl OmniSppf {
    /// Construct an [`OmniSppf`] block over `channels` channels.
    pub fn new(channels: usize, groups: usize, rng: &mut Rng) -> Result<Self> {
        let mid = (channels / 2).max(1);
        let cv1 = ConvGnSilu::new(channels, mid, 1, 1, 0, groups, rng)?;
        let pool = MaxPool2d::new(5, 1, 2);
        let cv2 = ConvGnSilu::new(4 * mid, channels, 1, 1, 0, groups, rng)?;
        Ok(Self { cv1, pool, cv2 })
    }

    /// Run `cv2(cat[y0, pool(y0), pool^2(y0), pool^3(y0)])`, reading the four pyramid branches in
    /// place via [`Tensor::conv2d_act_cat`] on GPU while preserving bit-exact CPU `grad`/`no_grad`
    /// parity via explicit concatenation.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y0 = self.cv1.forward(x)?;
        let y1 = self.pool.forward(&y0)?;
        let y2 = self.pool.forward(&y1)?;
        let y3 = self.pool.forward(&y2)?;
        if x.device().is_gpu() {
            let p = self.cv2.conv.config().params();
            let h = Tensor::conv2d_act_cat(
                &[&y0, &y1, &y2, &y3],
                &self.cv2.conv.weight,
                self.cv2.conv.bias.as_ref(),
                &p,
                None,
            )?;
            Ok(self.cv2.norm.forward_act(&h, NormAct::Silu)?)
        } else {
            let cat = Tensor::cat(&[y0, y1, y2, y3], 1)?;
            self.cv2.forward(&cat)
        }
    }
}

impl Module for OmniSppf {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("cv1", &self.cv1);
        f("cv2", &self.cv2);
    }
}

/// Pure GroupNorm + SiLU perception pyramid encoder (zero BatchNorm drift at `B = 1`).
///
/// Maps `[B, C_in, H, W]` (`[-1, 1]` pixels or VAE latents) into [`PerceptionPyramid`]
/// (`s0..p5` + `scene_vec [B, 2 * c5]`), with SPPF and 2-D RoPE global attention at `p5`.
pub struct OmniPerceptionEncoder {
    in_channels: usize,
    grad_checkpoint: bool,
    /// Full-resolution stem conv (`C_in -> c0`, 3×3 s=1).
    pub stem_conv: ConvGnSilu,
    /// Full-resolution stem residual block (`c0 -> c0`).
    pub stem_res: Arc<GnResBlock>,
    /// Stride-2 downsample to `s1` (`c0 -> c1`).
    pub down1: ConvGnSilu,
    /// Stage-1 residual block (`c1 -> c1`).
    pub stage1: Arc<GnResBlock>,
    /// Stride-2 downsample to `s2` (`c1 -> c2`).
    pub down2: ConvGnSilu,
    /// Stage-2 residual block (`c2 -> c2`).
    pub stage2: Arc<GnResBlock>,
    /// Stride-2 downsample to `p3` (`c2 -> c3`).
    pub down3: ConvGnSilu,
    /// Stage-3 residual blocks (`c3 -> c3`).
    pub stage3: Vec<Arc<GnResBlock>>,
    /// Stride-2 downsample to `p4` (`c3 -> c4`).
    pub down4: ConvGnSilu,
    /// Stage-4 residual blocks (`c4 -> c4`).
    pub stage4: Vec<Arc<GnResBlock>>,
    /// Stride-2 downsample to `p5` (`c4 -> c5`).
    pub down5: ConvGnSilu,
    /// Stage-5 residual blocks (`c5 -> c5`).
    pub stage5: Vec<Arc<GnResBlock>>,
    /// Lightweight multi-scale SPPF at `p5`.
    pub sppf: OmniSppf,
    /// Precomputed 2-D RoPE buffers for `p5` global attention.
    pub p5_rope: Arc<RoPE2d>,
    /// 2-D RoPE QK-RMSNorm global self-attention at `p5`.
    pub p5_attn: Arc<BottleneckAttnBlock>,
}

impl OmniPerceptionEncoder {
    /// Construct an [`OmniPerceptionEncoder`] matching `config`.
    pub fn new(config: &OmniModelConfig, rng: &mut Rng) -> Result<Self> {
        let spec = config.scale.spec();
        let [c0, c1, c2, c3, c4, c5] = spec.encoder;
        let groups = spec.groups;
        let n_blk = spec.blocks_per_level;

        let stem_conv = ConvGnSilu::new(config.latent_channels, c0, 3, 1, 1, groups, rng)?;
        let stem_res = Arc::new(GnResBlock::new(c0, c0, groups, rng)?);

        let down1 = ConvGnSilu::new(c0, c1, 3, 2, 1, groups, rng)?;
        let stage1 = Arc::new(GnResBlock::new(c1, c1, groups, rng)?);

        let down2 = ConvGnSilu::new(c1, c2, 3, 2, 1, groups, rng)?;
        let stage2 = Arc::new(GnResBlock::new(c2, c2, groups, rng)?);

        let down3 = ConvGnSilu::new(c2, c3, 3, 2, 1, groups, rng)?;
        let mut stage3 = Vec::with_capacity(n_blk);
        for _ in 0..n_blk {
            stage3.push(Arc::new(GnResBlock::new(c3, c3, groups, rng)?));
        }

        let down4 = ConvGnSilu::new(c3, c4, 3, 2, 1, groups, rng)?;
        let mut stage4 = Vec::with_capacity(n_blk);
        for _ in 0..n_blk {
            stage4.push(Arc::new(GnResBlock::new(c4, c4, groups, rng)?));
        }

        let down5 = ConvGnSilu::new(c4, c5, 3, 2, 1, groups, rng)?;
        let mut stage5 = Vec::with_capacity(n_blk);
        for _ in 0..n_blk {
            stage5.push(Arc::new(GnResBlock::new(c5, c5, groups, rng)?));
        }

        let sppf = OmniSppf::new(c5, groups, rng)?;
        let head_dim = c5 / spec.attn_heads;
        let p5_rope = Arc::new(RoPE2d::new(head_dim, config.max_grid_hw, config.max_grid_hw)?);
        let p5_attn = Arc::new(BottleneckAttnBlock::new(c5, spec.attn_heads, groups, rng)?);

        Ok(Self {
            in_channels: config.latent_channels,
            grad_checkpoint: config.grad_checkpoint,
            stem_conv,
            stem_res,
            down1,
            stage1,
            down2,
            stage2,
            down3,
            stage3,
            down4,
            stage4,
            down5,
            stage5,
            sppf,
            p5_rope,
            p5_attn,
        })
    }

    /// Enable or disable activation checkpointing across residual & attention blocks.
    pub fn set_grad_checkpoint(&mut self, on: bool) {
        self.grad_checkpoint = on;
    }

    fn validate_input(&self, x: &Tensor) -> Result<()> {
        let (_, c, h, w) = x.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "OmniPerceptionEncoder: expected [B, {}, H, W], got {:?}",
                self.in_channels,
                x.dims()
            ))
        })?;
        if c != self.in_channels {
            return Err(OmniError::Invalid(format!(
                "OmniPerceptionEncoder: expected {} input channels, got {c}",
                self.in_channels
            )));
        }
        if h < 32 || w < 32 || !h.is_multiple_of(32) || !w.is_multiple_of(32) {
            return Err(OmniError::Invalid(format!(
                "OmniPerceptionEncoder: spatial size {h}x{w} must be >= 32 and divisible by 32"
            )));
        }
        Ok(())
    }

    fn forward_from_s2(&self, s2: Tensor, need_scene_vec: bool) -> Result<NeckInputs> {
        let ckpt = self.grad_checkpoint;
        let mut p3 = self.down3.forward(&s2)?;
        for blk in &self.stage3 {
            p3 = run_gn_res_block(blk, &p3, ckpt)?;
        }

        let mut p4 = self.down4.forward(&p3)?;
        for blk in &self.stage4 {
            p4 = run_gn_res_block(blk, &p4, ckpt)?;
        }

        let mut p5 = self.down5.forward(&p4)?;
        for blk in &self.stage5 {
            p5 = run_gn_res_block(blk, &p5, ckpt)?;
        }
        p5 = self.sppf.forward(&p5)?;
        p5 = run_attn_block(&self.p5_attn, &self.p5_rope, &p5, ckpt)?;

        let scene_vec = if need_scene_vec {
            let p5_mean = p5.mean([2, 3], false)?;
            let p5_max = spatial_max_safe(&p5, p5_mean.dtype())?;
            Tensor::cat(&[p5_mean, p5_max], 1)?
        } else {
            // Lightweight placeholder when caller only consumes `(s2, p3, p4, p5)`.
            p5.clone()
        };

        Ok(NeckInputs { s2, p3, p4, p5, scene_vec })
    }

    /// Encode `[B, C_in, H, W]` (`H, W >= 32` and divisible by 32) into a [`PerceptionPyramid`].
    pub fn forward(&self, x: &Tensor) -> Result<PerceptionPyramid> {
        self.validate_input(x)?;
        let ckpt = self.grad_checkpoint;

        let s0 = run_gn_res_block(&self.stem_res, &self.stem_conv.forward(x)?, ckpt)?;
        let s1 = run_gn_res_block(&self.stage1, &self.down1.forward(&s0)?, ckpt)?;
        let s2 = run_gn_res_block(&self.stage2, &self.down2.forward(&s1)?, ckpt)?;
        let tail = self.forward_from_s2(s2, true)?;

        Ok(PerceptionPyramid {
            s0,
            s1,
            s2: tail.s2,
            p3: tail.p3,
            p4: tail.p4,
            p5: tail.p5,
            scene_vec: tail.scene_vec,
        })
    }

    /// Encode `[B, C_in, H, W]` into [`NeckInputs`], dropping `s0` (`[B, c0, H, W]`) and `s1`
    /// (`[B, c1, H/2, W/2]`) immediately after `down1`/`down2` so their GPU buffers return to
    /// the pool before the remaining encoder stages and neck execute.
    pub(crate) fn forward_neck_inputs(&self, x: &Tensor) -> Result<NeckInputs> {
        self.forward_neck_inputs_opt(x, true)
    }

    /// Like [`Self::forward_neck_inputs`], skipping `scene_vec` (`GAP/GMP/cat`) when `need_scene_vec == false`.
    pub(crate) fn forward_neck_inputs_opt(&self, x: &Tensor, need_scene_vec: bool) -> Result<NeckInputs> {
        self.validate_input(x)?;
        let ckpt = self.grad_checkpoint;

        let s1 = {
            let s0 = run_gn_res_block(&self.stem_res, &self.stem_conv.forward(x)?, ckpt)?;
            let d1 = self.down1.forward(&s0)?;
            drop(s0);
            run_gn_res_block(&self.stage1, &d1, ckpt)?
        };
        let s2 = {
            let d2 = self.down2.forward(&s1)?;
            drop(s1);
            run_gn_res_block(&self.stage2, &d2, ckpt)?
        };
        self.forward_from_s2(s2, need_scene_vec)
    }
}

impl Module for OmniPerceptionEncoder {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("stem_conv", &self.stem_conv);
        f("stem_res", self.stem_res.as_ref());
        f("down1", &self.down1);
        f("stage1", self.stage1.as_ref());
        f("down2", &self.down2);
        f("stage2", self.stage2.as_ref());
        f("down3", &self.down3);
        for (i, blk) in self.stage3.iter().enumerate() {
            f(&format!("stage3.{i}"), blk.as_ref());
        }
        f("down4", &self.down4);
        for (i, blk) in self.stage4.iter().enumerate() {
            f(&format!("stage4.{i}"), blk.as_ref());
        }
        f("down5", &self.down5);
        for (i, blk) in self.stage5.iter().enumerate() {
            f(&format!("stage5.{i}"), blk.as_ref());
        }
        f("sppf", &self.sppf);
        f("p5_rope", self.p5_rope.as_ref());
        f("p5_attn", self.p5_attn.as_ref());
    }
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
    use folo_nn::{Forward, Module};

    use super::OmniSppf;

    fn gpu() -> Option<Device> {
        let ctx = folo_gpu::GpuContext::shared().ok()?;
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            return None;
        }
        folo_gpu::init().ok()
    }

    fn assert_bit_identical(got: &Tensor, want: &Tensor, label: &str) {
        assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
        let g: Vec<u32> = got
            .to_dtype(DType::F32)
            .unwrap()
            .to_device(Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let w: Vec<u32> = want
            .to_dtype(DType::F32)
            .unwrap()
            .to_device(Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(g, w, "{label}: not bit-identical");
    }

    fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
        assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
        let g = got.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        let w = want.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
            assert!(
                (a - b).abs() <= atol + rtol * b.abs(),
                "{label}[{i}]: got {a}, want {b} (atol={atol}, rtol={rtol})"
            );
        }
    }

    fn ref_sppf_forward(sppf: &OmniSppf, x: &Tensor) -> Tensor {
        let y0 = sppf.cv1.forward(x).unwrap();
        let y1 = sppf.pool.forward(&y0).unwrap();
        let y2 = sppf.pool.forward(&y1).unwrap();
        let y3 = sppf.pool.forward(&y2).unwrap();
        let cat = Tensor::cat(&[y0, y1, y2, y3], 1).unwrap();
        sppf.cv2.forward(&cat).unwrap()
    }

    #[test]
    fn omni_sppf_conv2d_act_cat_parity_cpu_gpu_f16_amp() {
        let mut rng = Rng::seed(1101);
        let sppf_cpu = OmniSppf::new(16, 4, &mut rng).unwrap();
        let x_cpu = Tensor::randn([2, 16, 6, 6], 0.0, 0.5, &mut rng);
        let w_loss = Tensor::randn([2, 16, 6, 6], 0.0, 0.3, &mut rng);

        // 1. CPU no_grad forward parity vs explicit cat + cv2.
        let (y_eval, y_ref_eval) = {
            let _ng = no_grad();
            (sppf_cpu.forward(&x_cpu).unwrap(), ref_sppf_forward(&sppf_cpu, &x_cpu))
        };
        assert_bit_identical(&y_eval, &y_ref_eval, "sppf cpu no_grad");

        // 2. CPU autograd forward & backward parity (plus bit-exact grad vs no_grad parity).
        let x_grad = x_cpu.detach().requires_grad_();
        let x_ref_grad = x_cpu.detach().requires_grad_();
        let y_tr = sppf_cpu.forward(&x_grad).unwrap();
        let y_ref_tr = ref_sppf_forward(&sppf_cpu, &x_ref_grad);
        assert_bit_identical(&y_tr, &y_eval, "sppf cpu grad vs no_grad");
        assert_bit_identical(&y_tr, &y_ref_tr, "sppf cpu train fwd");
        let g_tr = y_tr.mul(&w_loss).unwrap().mean_all().unwrap().backward().unwrap();
        let g_ref = y_ref_tr.mul(&w_loss).unwrap().mean_all().unwrap().backward().unwrap();
        assert_close(g_tr.get(&x_grad).unwrap(), g_ref.get(&x_ref_grad).unwrap(), 1e-5, 1e-5, "sppf cpu dx");
        for (name, p) in sppf_cpu.named_parameters() {
            assert_close(
                g_tr.get(&p).unwrap(),
                g_ref.get(&p).unwrap(),
                1e-5,
                1e-5,
                &format!("sppf cpu grad {name}"),
            );
        }

        // 3. GPU F32, GPU F16, and GPU AMP (GradScaler 65536.0) parity.
        let Some(dev) = gpu() else { return };
        let mut sppf_gpu = OmniSppf::new(16, 4, &mut Rng::seed(1101)).unwrap();
        sppf_gpu.to_device(dev).unwrap();

        let x_g = x_cpu.to_device(dev).unwrap();
        let w_g = w_loss.to_device(dev).unwrap();
        let y_g_eval = {
            let _ng = no_grad();
            sppf_gpu.forward(&x_g).unwrap()
        };
        assert_close(&y_g_eval, &y_ref_eval, 2e-4, 2e-4, "sppf gpu f32 no_grad");

        let x_g_tr = x_g.detach().requires_grad_();
        let y_g_tr = sppf_gpu.forward(&x_g_tr).unwrap();
        assert_close(&y_g_tr, &y_ref_tr, 2e-4, 2e-4, "sppf gpu f32 train fwd");
        let g_g = y_g_tr.mul(&w_g).unwrap().mean_all().unwrap().backward().unwrap();
        assert_close(
            g_g.get(&x_g_tr).unwrap(),
            g_ref.get(&x_ref_grad).unwrap(),
            5e-4,
            5e-4,
            "sppf gpu f32 dx",
        );
        for ((name, pc), (_, pg)) in sppf_cpu.named_parameters().into_iter().zip(sppf_gpu.named_parameters())
        {
            assert_close(
                g_g.get(&pg).unwrap(),
                g_ref.get(&pc).unwrap(),
                5e-4,
                5e-4,
                &format!("sppf gpu f32 grad {name}"),
            );
        }

        if folo_core::backend::computes_f16(dev) {
            // GPU AMP training + GradScaler(65536.0) + AMP no_grad conv2d_act_cat.
            let y_amp_eval = {
                let _ng = no_grad();
                with_autocast(true, || sppf_gpu.forward(&x_g.to_dtype(DType::F16).unwrap()).unwrap())
            };
            assert_eq!(y_amp_eval.dtype(), DType::F16);
            assert_close(&y_amp_eval, &y_ref_eval, 2e-2, 2e-2, "sppf gpu amp no_grad");

            let x_amp = x_g.to_dtype(DType::F16).unwrap().detach().requires_grad_();
            let y_amp = with_autocast(true, || sppf_gpu.forward(&x_amp).unwrap());
            assert_eq!(y_amp.dtype(), DType::F16);
            assert_close(&y_amp, &y_ref_tr, 2e-2, 2e-2, "sppf gpu amp train fwd");
            let scaled = y_amp
                .to_dtype(DType::F32)
                .unwrap()
                .mul(&w_g)
                .unwrap()
                .mean_all()
                .unwrap()
                .mul_scalar(65_536.0)
                .unwrap();
            let g_amp = scaled.backward().unwrap();
            for (name, p) in sppf_gpu.named_parameters() {
                let g = g_amp.get(&p).unwrap_or_else(|| panic!("sppf amp missing grad {name}"));
                assert_eq!(g.dtype(), DType::F32, "sppf amp grad dtype {name}");
                let vals = g.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
                assert!(vals.iter().all(|v| v.is_finite()), "sppf amp non-finite grad {name}");
            }

            // Pure F16 inference.
            let mut sppf_f16 = OmniSppf::new(16, 4, &mut Rng::seed(1101)).unwrap();
            sppf_f16.to_dtype(DType::F16).unwrap();
            sppf_f16.to_device(dev).unwrap();
            let y_f16 = {
                let _ng = no_grad();
                sppf_f16.forward(&x_g.to_dtype(DType::F16).unwrap()).unwrap()
            };
            assert_eq!(y_f16.dtype(), DType::F16);
            assert_close(&y_f16, &y_ref_eval, 2e-2, 2e-2, "sppf gpu f16 eval");
        }
    }
}
