//! Bidirectional Vision ↔ World bridges:
//! - [`OmniPerceptionContext`]: once-per-step perception summary extracted outside the ODE substep loop.
//! - [`ObjectPriorInjector`]: zero-initialised Vision → World bottleneck + conditioning injector.
//! - [`FuturePyramid`] & [`FuturePyramidAdapter`]: World → Vision future multi-scale feature pyramid.

use folo_core::rng::Rng;
use folo_core::{DType, NormAct, Tensor};
use folo_nn::{Conv2d, Conv2dConfig, FiLM, Forward, GroupNorm, Linear, Module};

use super::neck::OmniNeckFeatures;
use super::ops::{ConvGnSilu, match_dtype, safe_groups, spatial_max_safe};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};

/// Perception summary extracted ONCE per environment step outside the ODE substep loop.
///
/// Consumed by [`ObjectPriorInjector`] (Vision → World conditioning) and [`super::dynamics::OmniRewardDoneHead`]
/// (object-grounded reward/done estimation).
#[derive(Debug, Clone)]
pub struct OmniPerceptionContext {
    /// Latest frame P3 neck features `[B, neck_c3, H/8, W/8]`.
    pub n3: Tensor,
    /// Latest frame P4 neck features `[B, neck_c4, H/16, W/16]`.
    pub n4: Tensor,
    /// Latest frame P5 neck features `[B, neck_c5, H/32, W/32]`.
    pub n5: Tensor,
    /// Latest frame P3 class saliency map `sigmoid(cls_logits_3)` `[B, num_classes, H/8, W/8]`.
    pub s3: Tensor,
    /// Latest frame P4 class saliency map `sigmoid(cls_logits_4)` `[B, num_classes, H/16, W/16]`.
    pub s4: Tensor,
    /// Latest frame P5 class saliency map `sigmoid(cls_logits_5)` `[B, num_classes, H/32, W/32]`.
    pub s5: Tensor,
    /// Temporal P3 feature motion `n3_last - n3_prev` (or zeros when `context_len == 1`) `[B, neck_c3, H/8, W/8]`.
    pub delta_n3: Tensor,
    /// Global P5 scene descriptor `cat[GAP(p5), GMP(p5)]` `[B, 2 * enc_c5]`.
    pub scene_vec: Tensor,
}

/// Precomputed Vision → World conditioning tensors extracted ONCE per environment step outside
/// the multi-step ODE loop (and optionally cached across consecutive `TemporalDetectEngine` frames).
#[derive(Debug, Clone)]
pub(crate) struct PreparedObjectPrior {
    /// Bottleneck spatial residual `[B, c_mid, H/8, W/8]`.
    pub spatial: Tensor,
    /// AdaGN conditioning vector residual `[B, cond_dim]`.
    pub cond: Tensor,
    /// Optional pre-pooled object grounding `[B, 2 * nc + neck_c3]` =
    /// `cat[GAP(s3), GMP(s3), GAP(|delta_n3|)]` for [`super::dynamics::OmniRewardDoneHead`].
    pub grounding: Option<Tensor>,
}

/// Pre-pool object-grounding descriptor `cat[GAP(s3), GMP(s3), GAP(|delta_n3|)]` once per step.
pub(crate) fn pool_object_grounding(s3: &Tensor, delta_n3: &Tensor) -> Result<Tensor> {
    let s3_mean = s3.mean([2, 3], false)?;
    let dt = s3_mean.dtype();
    let s3_max = spatial_max_safe(s3, dt)?;
    let dn3_abs_mean = match_dtype(&delta_n3.abs()?.mean([2, 3], false)?, dt)?;
    Ok(Tensor::cat(&[s3_mean, s3_max, dn3_abs_mean], 1)?)
}

/// Vision → World bridge injecting spatial object/motion priors into `OmniDynamicsCore`'s `H/8`
/// bottleneck and global scene/saliency modulation into the AdaGN conditioning vector `cond`.
///
/// Both output projections (`spatial_proj` and `cond_fc2`) are **zero-initialised** so at init
/// both residuals are identically `0.0`, preserving `x1_hat == (1 - tau) * c_last` exact.
pub struct ObjectPriorInjector {
    /// Spatial pre-norm over `cat[n3, s3, delta_n3]` (`2 * neck_c3 + num_classes`).
    pub spatial_norm: GroupNorm,
    /// Zero-initialised `Conv1x1(2 * neck_c3 + num_classes -> c_mid)` residual into bottleneck `H/8`.
    pub spatial_proj: Conv2d,
    /// Global scene/saliency MLP hidden layer (`neck_c4 + nc + neck_c5 + nc + 2 * enc_c5 -> cond_dim`).
    pub cond_fc1: Linear,
    /// Zero-initialised global conditioning modulation (`cond_dim -> cond_dim`).
    pub cond_fc2: Linear,
    neck_c3: usize,
    neck_c4: usize,
    neck_c5: usize,
    num_classes: usize,
    scene_dim: usize,
}

impl ObjectPriorInjector {
    /// Construct a zero-initialised [`ObjectPriorInjector`] matching `config`.
    pub fn new(config: &OmniModelConfig, rng: &mut Rng) -> Result<Self> {
        let spec = config.scale.spec();
        let [neck_c3, neck_c4, neck_c5] = spec.neck;
        let enc_c5 = spec.encoder[5];
        let c_mid = spec.dynamics[3];
        let nc = config.num_classes;
        let scene_dim = 2 * enc_c5;

        let spatial_in_ch = 2 * neck_c3 + nc;
        let spatial_norm = GroupNorm::new(safe_groups(spec.groups, spatial_in_ch), spatial_in_ch)?;
        let spatial_proj = Conv2d::from_tensors(
            Conv2dConfig::new(spatial_in_ch, c_mid, 1).padding(0),
            Tensor::zeros([c_mid, spatial_in_ch, 1, 1]).requires_grad_(),
            Some(Tensor::zeros([c_mid]).requires_grad_()),
        )?;

        let global_in_dim = neck_c4 + nc + neck_c5 + nc + scene_dim;
        let cond_fc1 = Linear::new(global_in_dim, spec.cond_dim, true, rng);
        let cond_fc2 = Linear::from_tensors(
            Tensor::zeros([spec.cond_dim, spec.cond_dim]).requires_grad_(),
            Some(Tensor::zeros([spec.cond_dim]).requires_grad_()),
        )?;

        Ok(Self {
            spatial_norm,
            spatial_proj,
            cond_fc1,
            cond_fc2,
            neck_c3,
            neck_c4,
            neck_c5,
            num_classes: nc,
            scene_dim,
        })
    }

    /// Compute `(spatial_delta [B, c_mid, H/8, W/8], cond_delta [B, cond_dim])` from `ctx`.
    pub fn forward(&self, ctx: &OmniPerceptionContext) -> Result<(Tensor, Tensor)> {
        let (b, cn3, h3, w3) = ctx.n3.dims4()?;
        let (bs3, cs3, hs3, ws3) = ctx.s3.dims4()?;
        let (bd3, cd3, hd3, wd3) = ctx.delta_n3.dims4()?;
        if cn3 != self.neck_c3
            || cs3 != self.num_classes
            || cd3 != self.neck_c3
            || (bs3, hs3, ws3) != (b, h3, w3)
            || (bd3, hd3, wd3) != (b, h3, w3)
        {
            return Err(OmniError::Invalid(format!(
                "ObjectPriorInjector: spatial context mismatch (n3={:?}, s3={:?}, delta_n3={:?}; expected nc={}, neck_c3={})",
                ctx.n3.dims(),
                ctx.s3.dims(),
                ctx.delta_n3.dims(),
                self.num_classes,
                self.neck_c3
            )));
        }
        let (_, cn4, _, _) = ctx.n4.dims4()?;
        let (_, cs4, _, _) = ctx.s4.dims4()?;
        let (_, cn5, _, _) = ctx.n5.dims4()?;
        let (_, cs5, _, _) = ctx.s5.dims4()?;
        let (bsv, dsv) = ctx.scene_vec.dims2()?;
        if cn4 != self.neck_c4
            || cs4 != self.num_classes
            || cn5 != self.neck_c5
            || cs5 != self.num_classes
            || bsv != b
            || dsv != self.scene_dim
        {
            return Err(OmniError::Invalid(format!(
                "ObjectPriorInjector: global context mismatch (n4={:?}, s4={:?}, n5={:?}, s5={:?}, scene_vec={:?})",
                ctx.n4.dims(),
                ctx.s4.dims(),
                ctx.n5.dims(),
                ctx.s5.dims(),
                ctx.scene_vec.dims()
            )));
        }

        // Align inputs to the active compute dtype: stay in `F16` under AMP autocast or `F16`
        // inference so `spatial_norm`, `spatial_proj`, `cond_fc1`, and `cond_fc2` avoid mid-graph
        // `F16 -> F32 -> F16` cast ping-pong while still matching weight dtype outside autocast.
        let amp_f16 = folo_core::autocast_dtype() == Some(DType::F16)
            && folo_core::backend::computes_f16(ctx.n3.device());
        let sp_w_dt = self.spatial_proj.weight.dtype();
        let sp_dt = if sp_w_dt == DType::F16 || amp_f16 { DType::F16 } else { sp_w_dt };
        let sp_cat = Tensor::cat(
            &[match_dtype(&ctx.n3, sp_dt)?, match_dtype(&ctx.s3, sp_dt)?, match_dtype(&ctx.delta_n3, sp_dt)?],
            1,
        )?;
        let sp_act = self.spatial_norm.forward_act(&sp_cat, NormAct::Silu)?;
        let spatial_delta = self.spatial_proj.forward(&sp_act)?;

        let fc_w_dt = self.cond_fc1.weight.dtype();
        let fc_dt = if fc_w_dt == DType::F16 || amp_f16 { DType::F16 } else { fc_w_dt };
        let gap_n4 = match_dtype(&ctx.n4.mean([2, 3], false)?, fc_dt)?;
        let gap_s4 = match_dtype(&ctx.s4.mean([2, 3], false)?, fc_dt)?;
        let gap_n5 = match_dtype(&ctx.n5.mean([2, 3], false)?, fc_dt)?;
        let gap_s5 = match_dtype(&ctx.s5.mean([2, 3], false)?, fc_dt)?;
        let sv = match_dtype(&ctx.scene_vec, fc_dt)?;
        let g_cat = Tensor::cat(&[gap_n4, gap_s4, gap_n5, gap_s5, sv], 1)?;
        let g_hid = self.cond_fc1.forward(&g_cat)?.silu()?;
        let cond_delta = self.cond_fc2.forward(&g_hid)?;

        Ok((spatial_delta, cond_delta))
    }

    /// Precompute `(spatial_delta, cond_delta)` and optional pooled object grounding ONCE per
    /// environment step outside multi-step ODE / CFG loops so [`OmniPerceptionContext`] can be
    /// dropped before `OmniDynamicsCore` allocates its UNet buffers.
    pub(crate) fn prepare(
        &self,
        ctx: &OmniPerceptionContext,
        include_grounding: bool,
    ) -> Result<PreparedObjectPrior> {
        let (spatial, cond) = self.forward(ctx)?;
        let grounding =
            if include_grounding { Some(pool_object_grounding(&ctx.s3, &ctx.delta_n3)?) } else { None };
        Ok(PreparedObjectPrior { spatial, cond, grounding })
    }
}

impl Module for ObjectPriorInjector {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("spatial_norm", &self.spatial_norm);
        f("spatial_proj", &self.spatial_proj);
        f("cond_fc1", &self.cond_fc1);
        f("cond_fc2", &self.cond_fc2);
    }
}

/// World → Vision future feature pyramid emitted by [`FuturePyramidAdapter`].
///
/// Matches the exact shapes of [`OmniNeckFeatures`] `{ n3, n4, n5 }`, plugging straight into both
/// [`super::detect_head::OmniDetectHead`] (anticipatory future detection) and
/// [`super::neck::PredictiveFusionGate`] (temporal occlusion/stress recovery).
#[derive(Debug, Clone)]
pub struct FuturePyramid {
    /// Stride-8 future features `[B, neck_c3, H/8, W/8]`.
    pub f3: Tensor,
    /// Stride-16 future features `[B, neck_c4, H/16, W/16]`.
    pub f4: Tensor,
    /// Stride-32 future features `[B, neck_c5, H/32, W/32]`.
    pub f5: Tensor,
}

impl FuturePyramid {
    /// View this [`FuturePyramid`] as [`OmniNeckFeatures`] for direct decoding via [`super::detect_head::OmniDetectHead`].
    pub fn as_neck_features(&self) -> OmniNeckFeatures {
        OmniNeckFeatures { n3: self.f3.clone(), n4: self.f4.clone(), n5: self.f5.clone() }
    }
}

/// World → Vision adapter projecting `OmniDynamicsCore`'s post-`mid_res2` feature `d3` (`H/8`)
/// modulated by `cond` into a 3-scale [`FuturePyramid`] `{ f3, f4, f5 }`.
pub struct FuturePyramidAdapter {
    /// Pre-FiLM GroupNorm on `d3` (`c_mid`).
    pub norm: GroupNorm,
    /// Action/time conditioning FiLM modulation on `d3`.
    pub film: FiLM,
    /// 1×1 projection `c_mid -> neck_c3` at `H/8`.
    pub proj3: ConvGnSilu,
    /// Stride-2 `Conv3x3 + GroupNorm + SiLU` (`neck_c3 -> neck_c4`) producing `f4` at `H/16`.
    pub down4: ConvGnSilu,
    /// Stride-2 `Conv3x3 + GroupNorm + SiLU` (`neck_c4 -> neck_c5`) producing `f5` at `H/32`.
    pub down5: ConvGnSilu,
    c_mid: usize,
}

impl FuturePyramidAdapter {
    /// Construct a [`FuturePyramidAdapter`] matching `config`.
    pub fn new(config: &OmniModelConfig, rng: &mut Rng) -> Result<Self> {
        let spec = config.scale.spec();
        let c_mid = spec.dynamics[3];
        let [nc3, nc4, nc5] = spec.neck;
        let groups = spec.groups;

        let norm = GroupNorm::new(safe_groups(groups, c_mid), c_mid)?;
        let film = FiLM::new(spec.cond_dim, c_mid)?;
        let proj3 = ConvGnSilu::new(c_mid, nc3, 1, 1, 0, groups, rng)?;
        let down4 = ConvGnSilu::new(nc3, nc4, 3, 2, 1, groups, rng)?;
        let down5 = ConvGnSilu::new(nc4, nc5, 3, 2, 1, groups, rng)?;
        Ok(Self { norm, film, proj3, down4, down5, c_mid })
    }

    /// Project dynamics bottleneck `d3 [B, c_mid, H/8, W/8]` and `cond [B, cond_dim]` into [`FuturePyramid`].
    pub fn forward(&self, d3: &Tensor, cond: &Tensor) -> Result<FuturePyramid> {
        let (_, c, _, _) = d3.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "FuturePyramidAdapter: expected [B, {}, H/8, W/8], got {:?}",
                self.c_mid,
                d3.dims()
            ))
        })?;
        if c != self.c_mid {
            return Err(OmniError::Invalid(format!(
                "FuturePyramidAdapter: d3 channels {c} != expected {}",
                self.c_mid
            )));
        }
        let (scale, shift) = self.film.project(cond)?;
        let h = self.norm.forward_film_act(d3, Some(&scale), Some(&shift), NormAct::Silu)?;
        let f3 = self.proj3.forward(&h)?;
        let f4 = self.down4.forward(&f3)?;
        let f5 = self.down5.forward(&f4)?;
        Ok(FuturePyramid { f3, f4, f5 })
    }
}

impl Module for FuturePyramidAdapter {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("norm", &self.norm);
        f("film", &self.film);
        f("proj3", &self.proj3);
        f("down4", &self.down4);
        f("down5", &self.down5);
    }
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
    use folo_nn::Module;
    use folo_world::WorldActionConfig;

    use super::{ObjectPriorInjector, OmniPerceptionContext};
    use crate::config::{OmniModelConfig, OmniScale};

    fn gpu() -> Option<Device> {
        let ctx = folo_gpu::GpuContext::shared().ok()?;
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            return None;
        }
        folo_gpu::init().ok()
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

    fn make_ctx(cfg: &OmniModelConfig, rng: &mut Rng) -> OmniPerceptionContext {
        let spec = cfg.scale.spec();
        let nc = cfg.num_classes;
        OmniPerceptionContext {
            n3: Tensor::randn([2, spec.neck[0], 4, 4], 0.0, 0.5, rng),
            n4: Tensor::randn([2, spec.neck[1], 2, 2], 0.0, 0.5, rng),
            n5: Tensor::randn([2, spec.neck[2], 1, 1], 0.0, 0.5, rng),
            s3: Tensor::rand_uniform([2, nc, 4, 4], 0.1, 0.9, rng),
            s4: Tensor::rand_uniform([2, nc, 2, 2], 0.1, 0.9, rng),
            s5: Tensor::rand_uniform([2, nc, 1, 1], 0.1, 0.9, rng),
            delta_n3: Tensor::randn([2, spec.neck[0], 4, 4], 0.0, 0.4, rng),
            scene_vec: Tensor::randn([2, 2 * spec.encoder[5]], 0.0, 0.5, rng),
        }
    }

    fn ctx_to(ctx: &OmniPerceptionContext, dev: Device, dt: DType, req: bool) -> OmniPerceptionContext {
        let mv = |t: &Tensor| {
            let x = t.detach().to_device(dev).unwrap().to_dtype(dt).unwrap();
            if req { x.requires_grad_() } else { x }
        };
        OmniPerceptionContext {
            n3: mv(&ctx.n3),
            n4: mv(&ctx.n4),
            n5: mv(&ctx.n5),
            s3: mv(&ctx.s3),
            s4: mv(&ctx.s4),
            s5: mv(&ctx.s5),
            delta_n3: mv(&ctx.delta_n3),
            scene_vec: mv(&ctx.scene_vec),
        }
    }

    fn perturb_injector(inj: &ObjectPriorInjector, rng: &mut Rng) {
        let _ng = no_grad();
        for (name, p) in inj.named_parameters() {
            if name.contains("spatial_proj.") || name.contains("cond_fc2.") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.25, rng)).unwrap();
            }
        }
    }

    #[test]
    fn object_prior_injector_amp_no_f32_leak_and_parity() {
        let cfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            3,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        );
        let inj_cpu = ObjectPriorInjector::new(&cfg, &mut Rng::seed(1401)).unwrap();
        let mut rng = Rng::seed(1402);
        perturb_injector(&inj_cpu, &mut rng);
        let ctx_cpu = make_ctx(&cfg, &mut rng);

        let (sp_cpu, cd_cpu) = {
            let _ng = no_grad();
            inj_cpu.forward(&ctx_cpu).unwrap()
        };
        assert_eq!((sp_cpu.dtype(), cd_cpu.dtype()), (DType::F32, DType::F32));
        // CPU autocast must remain F32 because CPU does not compute native F16.
        let (sp_cpu_ac, cd_cpu_ac) = with_autocast(true, || inj_cpu.forward(&ctx_cpu).unwrap());
        assert_eq!((sp_cpu_ac.dtype(), cd_cpu_ac.dtype()), (DType::F32, DType::F32));

        let ctx_c_tr = ctx_to(&ctx_cpu, Device::Cpu, DType::F32, true);
        let (sp_ct, cd_ct) = inj_cpu.forward(&ctx_c_tr).unwrap();
        let g_cpu = sp_ct
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&cd_ct.square().unwrap().mean_all().unwrap())
            .unwrap()
            .backward()
            .unwrap();

        let Some(dev) = gpu() else { return };
        let mut inj_gpu = ObjectPriorInjector::new(&cfg, &mut Rng::seed(1401)).unwrap();
        {
            let _ng = no_grad();
            for ((_, pc), (_, pg)) in inj_cpu.named_parameters().into_iter().zip(inj_gpu.named_parameters()) {
                pg.copy_from(&pc).unwrap();
            }
        }
        inj_gpu.to_device(dev).unwrap();

        // 1. GPU F32 forward & backward parity vs CPU.
        let ctx_gt = ctx_to(&ctx_cpu, dev, DType::F32, true);
        let (sp_gt, cd_gt) = inj_gpu.forward(&ctx_gt).unwrap();
        assert_close(&sp_gt, &sp_cpu, 3e-4, 3e-4, "bridge gpu f32 spatial");
        assert_close(&cd_gt, &cd_cpu, 3e-4, 3e-4, "bridge gpu f32 cond");
        let g_gpu = sp_gt
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&cd_gt.square().unwrap().mean_all().unwrap())
            .unwrap()
            .backward()
            .unwrap();
        for ((name, pc), (_, pg)) in inj_cpu.named_parameters().into_iter().zip(inj_gpu.named_parameters()) {
            assert_close(
                g_gpu.get(&pg).unwrap(),
                g_cpu.get(&pc).unwrap(),
                6e-4,
                6e-4,
                &format!("bridge gpu f32 grad {name}"),
            );
        }

        if folo_core::backend::computes_f16(dev) {
            // 2. GPU AMP training: F16 ctx into F32 master weights stays F16 end-to-end with F32 grads.
            let ctx_amp = ctx_to(&ctx_cpu, dev, DType::F16, true);
            let (sp_amp, cd_amp) = with_autocast(true, || inj_gpu.forward(&ctx_amp).unwrap());
            assert_eq!(sp_amp.dtype(), DType::F16, "AMP spatial_delta must remain F16");
            assert_eq!(cd_amp.dtype(), DType::F16, "AMP cond_delta must remain F16");
            assert_close(&sp_amp, &sp_cpu, 3e-2, 3e-2, "bridge gpu amp spatial");
            assert_close(&cd_amp, &cd_cpu, 3e-2, 3e-2, "bridge gpu amp cond");

            let amp_loss = sp_amp
                .to_dtype(DType::F32)
                .unwrap()
                .square()
                .unwrap()
                .mean_all()
                .unwrap()
                .add(&cd_amp.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap())
                .unwrap()
                .mul_scalar(65_536.0)
                .unwrap();
            let g_amp = amp_loss.backward().unwrap();
            for (name, p) in inj_gpu.named_parameters() {
                let g = g_amp.get(&p).unwrap_or_else(|| panic!("bridge amp missing grad {name}"));
                assert_eq!(g.dtype(), DType::F32, "bridge amp grad dtype {name}");
                let vals = g.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
                assert!(vals.iter().all(|v| v.is_finite()), "bridge amp non-finite grad {name}");
                assert!(vals.iter().any(|v| v.abs() > 0.0), "bridge amp zero grad {name}");
            }

            // 3. GPU AMP no_grad (validation) returns F16 without F32 leak.
            let (sp_av, cd_av) = {
                let _ng = no_grad();
                with_autocast(true, || inj_gpu.forward(&ctx_to(&ctx_cpu, dev, DType::F16, false)).unwrap())
            };
            assert_eq!((sp_av.dtype(), cd_av.dtype()), (DType::F16, DType::F16));

            // 4. F32 model + F16 ctx OUTSIDE autocast still aligns cleanly to F32.
            let (sp_mix, cd_mix) = {
                let _ng = no_grad();
                inj_gpu.forward(&ctx_to(&ctx_cpu, dev, DType::F16, false)).unwrap()
            };
            assert_eq!((sp_mix.dtype(), cd_mix.dtype()), (DType::F32, DType::F32));

            // 5. F16 model + F16 ctx AND F16 model + F32 ctx both produce F16 outputs.
            let mut inj_f16 = ObjectPriorInjector::new(&cfg, &mut Rng::seed(1401)).unwrap();
            {
                let _ng = no_grad();
                for ((_, pc), (_, pf)) in
                    inj_cpu.named_parameters().into_iter().zip(inj_f16.named_parameters())
                {
                    pf.copy_from(&pc).unwrap();
                }
            }
            inj_f16.to_dtype(DType::F16).unwrap();
            inj_f16.to_device(dev).unwrap();
            let _ng = no_grad();
            let (sp_f16, cd_f16) = inj_f16.forward(&ctx_to(&ctx_cpu, dev, DType::F16, false)).unwrap();
            assert_eq!((sp_f16.dtype(), cd_f16.dtype()), (DType::F16, DType::F16));
            assert_close(&sp_f16, &sp_cpu, 3e-2, 3e-2, "bridge gpu f16 spatial");
            assert_close(&cd_f16, &cd_cpu, 3e-2, 3e-2, "bridge gpu f16 cond");
            let (sp_f16_m, cd_f16_m) = inj_f16.forward(&ctx_to(&ctx_cpu, dev, DType::F32, false)).unwrap();
            assert_eq!((sp_f16_m.dtype(), cd_f16_m.dtype()), (DType::F16, DType::F16));
        }
    }
}
