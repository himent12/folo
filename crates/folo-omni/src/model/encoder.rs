//! Multi-scale GroupNorm + SiLU perception pyramid backbone ([`OmniPerceptionEncoder`]).

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{NormAct, Tensor};
use folo_nn::{Forward, MaxPool2d, Module, RoPE2d};
use folo_vision::model::v2::space_to_depth_2x2;
use folo_world::BottleneckAttnBlock;

use super::fused_gpu::group_norm_film_act_infer;
use super::ops::{ConvGnSilu, GnResBlock, run_attn_block_windowed, run_gn_res_block, spatial_max_safe};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result, ensure_omni};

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
    /// Full-resolution stem features `[B, c0, H, W]` (stride 1), or the raw input `[B, C_in, H, W]`
    /// when `spd_stem == true` (which bypasses the stride-1 stem via lossless `2x2` space-to-depth).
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
            group_norm_film_act_infer(&self.cv2.norm, &h, None, None, NormAct::Silu)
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
    attn_window: usize,
    /// Full-resolution stem conv (`C_in -> c0`, 3×3 s=1) when `spd_stem == false`.
    pub stem_conv: Option<ConvGnSilu>,
    /// Full-resolution stem residual block (`c0 -> c0`) when `spd_stem == false`.
    pub stem_res: Option<Arc<GnResBlock>>,
    /// Stride-2 downsample to `s1` (`c0 -> c1`) when `spd_stem == false`.
    pub down1: Option<ConvGnSilu>,
    /// Lossless 2×2 space-to-depth stem projection (`4 * C_in -> c1`, 1×1) when `spd_stem == true`.
    pub stem_spd: Option<ConvGnSilu>,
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

        let in_channels = config.perception_in_channels();
        let (stem_conv, stem_res, down1, stem_spd) = if config.spd_stem {
            let spd = ConvGnSilu::new(4 * in_channels, c1, 1, 1, 0, groups, rng)?;
            (None, None, None, Some(spd))
        } else {
            let sc = ConvGnSilu::new(in_channels, c0, 3, 1, 1, groups, rng)?;
            let sr = Arc::new(GnResBlock::new(c0, c0, groups, rng)?);
            let d1 = ConvGnSilu::new(c0, c1, 3, 2, 1, groups, rng)?;
            (Some(sc), Some(sr), Some(d1), None)
        };
        let stage1 = Arc::new(GnResBlock::new(c1, c1, groups, rng)?);

        let down2 = ConvGnSilu::new(c1, c2, 3, 2, 1, groups, rng)?;
        let stage2 = Arc::new(GnResBlock::new(c2, c2, groups, rng)?);

        let mk_stage = |c: usize, rng: &mut Rng| -> Result<Vec<Arc<GnResBlock>>> {
            (0..n_blk).map(|_| Ok(Arc::new(GnResBlock::new(c, c, groups, rng)?))).collect()
        };
        let down3 = ConvGnSilu::new(c2, c3, 3, 2, 1, groups, rng)?;
        let stage3 = mk_stage(c3, rng)?;
        let down4 = ConvGnSilu::new(c3, c4, 3, 2, 1, groups, rng)?;
        let stage4 = mk_stage(c4, rng)?;
        let down5 = ConvGnSilu::new(c4, c5, 3, 2, 1, groups, rng)?;
        let stage5 = mk_stage(c5, rng)?;

        let sppf = OmniSppf::new(c5, groups, rng)?;
        let head_dim = c5 / spec.attn_heads;
        let p5_rope = Arc::new(RoPE2d::new(head_dim, config.max_grid_hw, config.max_grid_hw)?);
        let p5_attn = Arc::new(BottleneckAttnBlock::new(c5, spec.attn_heads, groups, rng)?);

        Ok(Self {
            in_channels,
            grad_checkpoint: config.grad_checkpoint,
            attn_window: config.attn_window,
            stem_conv,
            stem_res,
            down1,
            stem_spd,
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
        ensure_omni!(
            c == self.in_channels,
            "OmniPerceptionEncoder: expected {} input channels, got {c}",
            self.in_channels
        );
        ensure_omni!(
            h >= 32 && w >= 32 && h.is_multiple_of(32) && w.is_multiple_of(32),
            "OmniPerceptionEncoder: spatial size {h}x{w} must be >= 32 and divisible by 32"
        );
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
        p5 = run_attn_block_windowed(&self.p5_attn, &self.p5_rope, &p5, self.attn_window, 0, ckpt)?;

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

        let (s0, s1) = if let Some(ref spd) = self.stem_spd {
            let d1 = spd.forward(&space_to_depth_2x2(x)?)?;
            let s1 = run_gn_res_block(&self.stage1, &d1, ckpt)?;
            (x.clone(), s1)
        } else {
            let s0 = run_gn_res_block(
                self.stem_res.as_ref().expect("stem_res"),
                &self.stem_conv.as_ref().expect("stem_conv").forward(x)?,
                ckpt,
            )?;
            let s1 =
                run_gn_res_block(&self.stage1, &self.down1.as_ref().expect("down1").forward(&s0)?, ckpt)?;
            (s0, s1)
        };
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

        let s1 = if let Some(ref spd) = self.stem_spd {
            let d1 = spd.forward(&space_to_depth_2x2(x)?)?;
            run_gn_res_block(&self.stage1, &d1, ckpt)?
        } else {
            let s0 = run_gn_res_block(
                self.stem_res.as_ref().expect("stem_res"),
                &self.stem_conv.as_ref().expect("stem_conv").forward(x)?,
                ckpt,
            )?;
            let d1 = self.down1.as_ref().expect("down1").forward(&s0)?;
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
        if let Some(ref sc) = self.stem_conv {
            f("stem_conv", sc);
        }
        if let Some(ref sr) = self.stem_res {
            f("stem_res", sr.as_ref());
        }
        if let Some(ref d1) = self.down1 {
            f("down1", d1);
        }
        if let Some(ref spd) = self.stem_spd {
            f("stem_spd", spd);
        }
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
    use folo_core::{DType, Tensor, no_grad, with_autocast};
    use folo_nn::{Forward, Module};

    use super::OmniSppf;
    use crate::test_util::{gpu, max_diff, to_cpu_f32};

    #[test]
    fn omni_sppf_conv2d_act_cat_parity_cpu_and_gpu_amp() {
        let mut rng = Rng::seed(1101);
        let sppf = OmniSppf::new(16, 4, &mut rng).unwrap();
        let x = Tensor::randn([2, 16, 6, 6], 0.0, 0.5, &mut rng);
        let w = Tensor::randn([2, 16, 6, 6], 0.0, 0.3, &mut rng);
        let ref_fwd = |inp: &Tensor| {
            let y0 = sppf.cv1.forward(inp).unwrap();
            let y1 = sppf.pool.forward(&y0).unwrap();
            let y2 = sppf.pool.forward(&y1).unwrap();
            let y3 = sppf.pool.forward(&y2).unwrap();
            sppf.cv2.forward(&Tensor::cat(&[y0, y1, y2, y3], 1).unwrap()).unwrap()
        };
        let (yg, yr) =
            (sppf.forward(&x.detach().requires_grad_()).unwrap(), ref_fwd(&x.detach().requires_grad_()));
        assert_eq!(
            yg.to_vec::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            yr.to_vec::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let (gg, gr) = (
            yg.mul(&w).unwrap().mean_all().unwrap().backward().unwrap(),
            yr.mul(&w).unwrap().mean_all().unwrap().backward().unwrap(),
        );
        for (_, p) in sppf.named_parameters() {
            assert!(max_diff(gg.get(&p).unwrap(), gr.get(&p).unwrap()) < 1e-5);
        }

        let Some(dev) = gpu() else { return };
        let mut sg = OmniSppf::new(16, 4, &mut Rng::seed(1101)).unwrap();
        sg.to_device(dev).unwrap();
        let xg = x.to_device(dev).unwrap();
        let yge = {
            let _ng = no_grad();
            sg.forward(&xg).unwrap()
        };
        assert!(max_diff(&yge, &yr) < 3e-4);
        if folo_core::backend::computes_f16(dev) {
            let xa = xg.to_dtype(DType::F16).unwrap().detach().requires_grad_();
            let ya = with_autocast(true, || sg.forward(&xa).unwrap());
            assert_eq!(ya.dtype(), DType::F16);
            let ga = ya
                .to_dtype(DType::F32)
                .unwrap()
                .mul(&w.to_device(dev).unwrap())
                .unwrap()
                .mean_all()
                .unwrap()
                .mul_scalar(65_536.0)
                .unwrap()
                .backward()
                .unwrap();
            for (_, p) in sg.named_parameters() {
                let g = ga.get(&p).unwrap();
                assert!(g.dtype() == DType::F32 && to_cpu_f32(g).iter().all(|v| v.is_finite()));
            }
        }
    }
}
